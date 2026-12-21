"""HTTP side of the bridge: OpenAI-Realtime-style WebRTC signaling plus the call_id sideband socket."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import logging
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web
from yarl import URL

from .backend import BackendError
from .call import Call, CallClosed
from .config import OVERRIDES_FILE, Config
from .sdp import MAX_SDP_BYTES, SdpError, check_offer
from .status import write_status

log = logging.getLogger(__name__)

MAX_WS_MESSAGE = 1 << 20
OVERRIDES_POLL_S = 1.0


@dataclass(frozen=True)
class ConfigSource:
    """Rebuilds the effective config from the overrides stored in `state`. `load` returns the config with the
    overrides revision it was built from, and raises ConfigError when the stored overrides are unusable."""

    load: Callable[[], tuple[Config, int]]
    state: Path


def _signature(path: Path) -> tuple[int, int, int] | None:
    """Identity of overrides.toml. The writer replaces the file, so the inode changes on every write."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": {"message": message}}, status=status)


def _is_wildcard(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip("[]")).is_unspecified
    except ValueError:
        return False


def _canonical(authority: str, ports: frozenset[int]) -> str:
    """Port 80 is the HTTP default, so `localhost` and `localhost:80` name the same bridge when 80 is bound."""
    authority = authority.lower()
    if 80 in ports and authority.endswith(":80"):
        return authority[:-3]
    return authority


def _trusted_authorities(cfg: Config, ports: frozenset[int]) -> frozenset[str]:
    names = {"127.0.0.1", "localhost", "localhost.", "[::1]"}
    host = cfg.server.host
    if not _is_wildcard(host):
        bare = host.strip("[]").lower()
        names.add(f"[{bare}]" if ":" in bare else bare)
    return frozenset(_canonical(f"{name}:{port}", ports) for name in names for port in ports)


class Bridge:
    def __init__(self, cfg: Config, ports: frozenset[int], idle_exit: float | None = None, source: ConfigSource | None = None):
        self.cfg = cfg
        self.source = source
        self.revision: int | None = None  # overrides revision applied to cfg
        self.applied_at: str | None = None
        self.last_error: str | None = None  # the latest attempt that failed to apply, cleared by a success
        self.overrides_error: str | None = None  # the stored overrides do not load
        self.call: Call | None = None
        self.lock = asyncio.Lock()
        self.idle_exit = idle_exit
        self.last_activity = time.monotonic()
        self.stopped = asyncio.Event()
        self.shutting_down = False
        # Strong references: a close task must outlive the request that started it.
        self._closes: set[asyncio.Future] = set()
        self._ports = ports
        self._authorities = _trusted_authorities(cfg, ports)

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self._check_host, self._check_origin, self._auth], client_max_size=MAX_SDP_BYTES)
        base = self.cfg.server.base_path
        app.router.add_post(f"{base}/realtime/calls", self.create_call)
        app.router.add_get(f"{base}/realtime", self.sideband)
        app.router.add_get("/healthz", self.health)
        app.on_shutdown.append(self._shutdown)
        if self.idle_exit:
            app.on_startup.append(self._start_idle_watch)
        return app

    # Host and Origin checks defeat DNS rebinding and cross-site requests from a browser; no request reaches a handler otherwise.
    @web.middleware
    async def _check_host(self, request: web.Request, handler):
        hosts = request.headers.getall("Host", [])
        if len(hosts) != 1:
            log.warning("refused a request without exactly one Host header")
            return _error(400, "exactly one Host header is required")
        host = _canonical(hosts[0], self._ports)
        target = request.raw_path
        if not target.startswith("/") and _canonical(URL(target).raw_authority, self._ports) != host:
            log.warning("refused a request whose target authority differs from Host")
            return _error(400, "request target and Host disagree")
        if host not in self._authorities:
            log.warning("refused a request with a foreign Host header")
            return _error(421, "unexpected Host header")
        return await handler(request)

    @web.middleware
    async def _check_origin(self, request: web.Request, handler):
        origin = request.headers.get("Origin")
        if origin is not None and not self._trusts_origin(origin):
            log.warning("refused a request with a foreign Origin header")
            return _error(403, "origin not allowed")
        return await handler(request)

    def _trusts_origin(self, origin: str) -> bool:
        scheme, _, authority = origin.lower().partition("://")
        return scheme == "http" and _canonical(authority, self._ports) in self._authorities

    @web.middleware
    async def _auth(self, request: web.Request, handler):
        key = self.cfg.server.api_key
        if key and request.path != "/healthz":
            given = request.headers.get("Authorization", "").encode("utf-8", "surrogateescape")
            if not hmac.compare_digest(given, f"Bearer {key}".encode()):
                return _error(401, "invalid API key")
        return await handler(request)

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def create_call(self, request: web.Request) -> web.Response:
        if request.content_type != "application/sdp":
            return _error(415, "Content-Type must be application/sdp")
        try:
            body = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return _error(413, "SDP offer too large")
        # The slot is taken before the offer check, so a competing POST gets 409 while this one is still being checked.
        async with self.lock:
            previous = self.call
            if previous is not None and previous.closing:
                await previous.closed.wait()
            elif previous is not None:
                return _error(409, "a live call is already active; only one call at a time")
            # Checked after the wait: shutdown closes only the call it finds, so one admitted later would leave its model.
            if self.shutting_down:
                return _error(503, "the bridge is shutting down")
            call = Call(self.cfg)
            self.call = call
            self.last_activity = time.monotonic()
            asyncio.create_task(self._forget_when_closed(call))
            self._publish()
        try:
            offer = await check_offer(body)
        except SdpError as e:
            log.info("offer refused: %s", e)
            await self._abandon(call)
            return _error(400, "invalid SDP offer")
        except BaseException:
            await self._abandon(call)
            raise
        try:
            answer = await call.start(offer)
        except CallClosed:
            return _error(503, "call closed before setup")
        except BackendError as e:
            log.error("call %s: %s", call.id, e)
            await self._abandon(call)
            return _error(503, "model unavailable")
        except Exception:
            log.exception("call %s: setup failed", call.id)
            await self._abandon(call)
            return _error(500, "call setup failed")
        except BaseException:
            await self._abandon(call)
            raise
        log.info("call %s answered (model loaded in %.2f s)", call.id, call.backend.load_seconds or 0)
        return web.Response(
            status=201,
            text=answer,
            content_type="application/sdp",
            headers={"Location": f"{self.cfg.server.base_path}/realtime/calls/{call.id}"},
        )

    async def _abandon(self, call: Call) -> None:
        # A cancelled request must not interrupt the close, and a failed close must not replace the setup error the client gets.
        close = asyncio.ensure_future(call.close("setup failed"))
        self._closes.add(close)
        close.add_done_callback(self._close_done)
        await asyncio.wait({close})

    def _close_done(self, close: asyncio.Future) -> None:
        self._closes.discard(close)
        if not close.cancelled() and close.exception() is not None:
            log.error("closing an abandoned call failed", exc_info=close.exception())

    async def _forget_when_closed(self, call: Call) -> None:
        await call.closed.wait()
        if self.call is call:
            self.call = None
        self.last_activity = time.monotonic()
        self._publish()

    async def sideband(self, request: web.Request) -> web.StreamResponse:
        call_id = request.query.get("call_id", "")
        call = self.call
        if call is None or call.id != call_id or call.closing:
            return web.json_response({"error": {"message": f"unknown call {call_id!r}"}}, status=404)
        if not call.ready:
            return _error(404, "call not ready")
        if call.ws is not None:
            return _error(409, "the call already has a sideband socket")
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=MAX_WS_MESSAGE)
        await ws.prepare(request)
        await call.serve_sideband(ws, request.transport)
        return ws

    def reconfigure(self, cfg: Config) -> None:
        """Applies cfg live. The server section stays as started (address, base path, api key); only the connect
        timeout is read per call, so it alone is taken over."""
        cfg = replace(cfg, server=replace(self.cfg.server, ws_connect_timeout=cfg.server.ws_connect_timeout))
        if self.call is not None:
            self.call.reconfigure(cfg)
        self.cfg = cfg

    async def watch_overrides(self) -> None:
        path = self.source.state / OVERRIDES_FILE
        seen = _signature(path)
        self._reload()
        while True:
            await asyncio.sleep(OVERRIDES_POLL_S)
            try:
                sig = _signature(path)
                if sig != seen:
                    seen = sig
                    self._reload()
            except Exception:
                # The watcher must outlive any one reload; the next change is tried again.
                log.exception("overrides watcher step failed")

    def _reload(self) -> None:
        """Applies the stored overrides. A candidate that fails leaves the applied settings in place."""
        try:
            cfg, revision = self.source.load()
        except Exception as e:  # any failure to load, a RecursionError on a deeply nested file included
            self.overrides_error = self.last_error = str(e)
            log.warning("stored overrides unusable; keeping the applied settings (see status.json)")
            self._publish()
            return
        self.overrides_error = None
        try:
            self.reconfigure(cfg)
        except Exception as e:
            self.last_error = str(e)
            log.error("overrides revision %d not applied (%s); keeping the applied settings", revision, type(e).__name__)
            self._publish()
            return
        self.revision = revision
        self.applied_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.last_error = None
        log.info("overrides revision %d applied", revision)
        self._publish()

    def _publish(self) -> None:
        """Writes status.json. It is advisory: a failed write is logged and never fails the bridge or its call."""
        if self.source is None:
            return
        try:
            write_status(self.source.state, {
                "revision": self.revision,
                "applied_at": self.applied_at,
                "last_error": self.last_error,
                "overrides_error": self.overrides_error,
                "active_call": self.call is not None,
            })
        except OSError as e:
            log.error("cannot write status.json: %s", e)

    async def _shutdown(self, app: web.Application) -> None:
        self.shutting_down = True
        if self.call is not None:
            await self.call.close("bridge shutting down")

    async def _start_idle_watch(self, app: web.Application) -> None:
        asyncio.create_task(self._idle_watch())

    async def _idle_watch(self) -> None:
        while True:
            await asyncio.sleep(1)
            if self.call is None and time.monotonic() - self.last_activity > self.idle_exit:
                log.info("idle for %.0f s, exiting", self.idle_exit)
                self.stopped.set()
                return


async def run(cfg: Config, sockets: list[socket.socket] | None = None, idle_exit: float | None = None, source: ConfigSource | None = None) -> None:
    ports = frozenset(s.getsockname()[1] for s in sockets) if sockets else frozenset({cfg.server.port})
    bridge = Bridge(cfg, ports, idle_exit, source)
    # No access log: aiohttp would record the call id from the sideband URL; the bridge logs its own call events.
    # Handler cancellation: omp drops its POST when the user ends /live during the model load, and that must end the call.
    runner = web.AppRunner(bridge.app(), handle_signals=False, access_log=None, handler_cancellation=True)
    await runner.setup()
    if sockets:
        for sock in sockets:
            await web.SockSite(runner, sock).start()
        log.info("listening on launchd sockets")
    else:
        await web.TCPSite(runner, cfg.server.host, cfg.server.port).start()
        log.info("listening on http://%s:%d%s (model %s:%s)", cfg.server.host, cfg.server.port,
                 cfg.server.base_path, cfg.backend.model, cfg.backend.quant)
    watch = asyncio.create_task(bridge.watch_overrides()) if source is not None else None
    try:
        await bridge.stopped.wait()
    finally:
        if watch is not None:
            watch.cancel()
        await runner.cleanup()
