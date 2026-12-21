"""The llama-server child that holds the model for the length of one call."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import signal
import socket
import time

import aiohttp

from .config import BackendConfig

log = logging.getLogger(__name__)

# The child's alias is this prefix plus a per-spawn nonce, and readiness requires it. It reaches the child through the
# environment: any user on the Mac can read a process's arguments, take the port first and pass for the child.
ALIAS_PREFIX = "omp-local-live"
KILL_GRACE_SECONDS = 2.0
PORT_ATTEMPTS = 3
# Debugging and tests only: a fixed key for the child instead of a fresh one per spawn. Same trust level as config.toml.
LLAMA_KEY_ENV = "OMP_LOCAL_LIVE_LLAMA_API_KEY"
# One RFC 6750 Bearer token: llama.cpp reads LLAMA_API_KEY as a comma-separated list, so commas are refused.
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
_BEARER_TOKEN_MAX = 128
# Trace output makes llama-server log a fragment of the API key into the persistent log.
_VERBOSITY_FLAGS = frozenset({"-v", "--verbose", "--log-verbose", "-lv", "--verbosity", "--log-verbosity"})

# The child runs under a tiny shell that stops its whole process group, helpers included, within about three seconds
# if the bridge dies without cleaning up (SIGKILL, crash), so no model stays resident. The shell is the group leader.
_WATCHDOG = (
    'trap \'kill -TERM "$c" 2>/dev/null\' TERM INT HUP; "$@" & c=$!; '
    'while kill -0 "$c" 2>/dev/null && kill -0 "$BRIDGE_PID" 2>/dev/null; do sleep 1; done; '
    'if kill -0 "$c" 2>/dev/null; then '
    'kill -TERM -- -$$ 2>/dev/null; i=0; '
    'while kill -0 "$c" 2>/dev/null && [ $i -lt 20 ]; do sleep 0.1; i=$((i+1)); done; '
    'kill -KILL -- -$$; fi; '
    'wait "$c"'
)

_live_groups: set[int] = set()

# The child inherits nothing else: the bridge's environment can carry secrets that a model server has no use for.
_CHILD_ENV = ("PATH", "HOME", "TMPDIR", "LANG")


def _child_api_key() -> str:
    key = os.environ.get(LLAMA_KEY_ENV)
    if not key:
        return secrets.token_urlsafe(24)
    if len(key) > _BEARER_TOKEN_MAX or not _BEARER_TOKEN.fullmatch(key):
        raise BackendError(
            f"{LLAMA_KEY_ENV} must be one Bearer token of at most {_BEARER_TOKEN_MAX} characters from A-Z a-z 0-9 . _ ~ + / - =; the value is not shown"
        )
    return key


def _listed(value) -> list:
    return value if isinstance(value, list) else []


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_free(port: int) -> bool:
    # SO_REUSEADDR, as llama-server binds, so sockets left in TIME_WAIT do not count as taken.
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _signal_group(pgid: int, sig: int) -> bool:
    """False when the group has no process left to signal. macOS reports a group of only zombies as EPERM, not ESRCH."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _group_alive(pgid: int) -> bool:
    return _signal_group(pgid, 0)


def kill_all_sync() -> None:
    """Kills every live model process group; for atexit and signal handlers, where no event loop runs."""
    alive = {pgid for pgid in _live_groups if _signal_group(pgid, signal.SIGTERM)}
    deadline = time.monotonic() + KILL_GRACE_SECONDS
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = {pgid for pgid in alive if _group_alive(pgid)}
    for pgid in alive:
        _signal_group(pgid, signal.SIGKILL)
    _live_groups.clear()


class BackendError(RuntimeError):
    pass


class LlamaServer:
    def __init__(self, cfg: BackendConfig):
        self.cfg = cfg
        self.port = cfg.port
        self.alias = ""  # per spawn
        self.api_key = ""  # per spawn; the child reads it from LLAMA_API_KEY
        self.proc: asyncio.subprocess.Process | None = None
        self.load_seconds: float | None = None
        self._spawning: asyncio.Task | None = None
        self._log_handle = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def pid(self) -> int | None:
        """Process group of the model child (its watchdog shell is the group leader)."""
        return self.proc.pid if self.proc else None

    def command(self) -> list[str]:
        c = self.cfg
        return [
            c.llama_server,
            "-m", str(c.model_path),
            "--mmproj", str(c.mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(c.context),
            "-np", str(c.slots),
            "--kv-unified",
            "--reasoning", "off",
            "--temp", "0",
            "--cache-ram", "0",
            "--no-webui",
            "--offline",
            *c.extra_args,
        ]

    async def start(self) -> None:
        for path in (self.cfg.model_path, self.cfg.mmproj_path):
            if not path.exists():
                raise BackendError(f"model file missing: {path} (run `uv run omp-local-live download`)")
        if any(arg.split("=", 1)[0] in _VERBOSITY_FLAGS for arg in self.cfg.extra_args):
            raise BackendError("backend.extra_args may not set llama-server log verbosity: trace output can carry the API key")
        self.cfg.log_file.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        fd = os.open(self.cfg.log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._log_handle = os.fdopen(fd, "ab")
        t0 = time.monotonic()
        # A fixed port is taken as configured; a dynamic one is re-picked when the child exits before ready (a lost bind race).
        attempts = 1 if self.cfg.port else PORT_ATTEMPTS
        try:
            for attempt in range(1, attempts + 1):
                self.port = self.cfg.port or _free_port()
                try:
                    if self.cfg.port and not _port_free(self.port):
                        raise BackendError(f"port {self.port} is in use")
                    await self._launch()
                    log.info("llama-server group %d starting on port %d (%s)", self.proc.pid, self.port, self.cfg.model_file)
                    await self._wait_ready(t0)
                    break
                except BackendError:
                    exited = self.proc is not None and self.proc.returncode is not None
                    await self._terminate()
                    if not exited or attempt == attempts:
                        raise
                    log.warning("llama-server exited before ready on port %d, retrying on a new port", self.port)
        except BaseException:
            await self.stop()
            raise
        self.load_seconds = time.monotonic() - t0
        log.info("llama-server ready in %.2f s", self.load_seconds)

    async def _launch(self) -> None:
        self.alias = f"{ALIAS_PREFIX}-{secrets.token_hex(6)}"
        self.api_key = _child_api_key()
        self._spawning = asyncio.ensure_future(self._exec())
        # Shielded so a cancelled start cannot leave a half-made child; `_terminate` waits for the spawn and then kills it.
        await asyncio.shield(self._spawning)

    async def _exec(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", _WATCHDOG, "omp-local-live-watchdog", *self.command(),
            env={
                **{k: os.environ[k] for k in _CHILD_ENV if k in os.environ},
                "BRIDGE_PID": str(os.getpid()),
                "LLAMA_API_KEY": self.api_key,
                "LLAMA_ARG_ALIAS": self.alias,
            },
            stdin=asyncio.subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=self._log_handle,
            start_new_session=True,
        )
        _live_groups.add(self.proc.pid)

    async def _wait_ready(self, t0: float) -> None:
        deadline = t0 + self.cfg.load_timeout
        timeout = aiohttp.ClientTimeout(total=2)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as http:
            while True:
                if self.proc.returncode is not None:
                    raise BackendError(f"llama-server exited with code {self.proc.returncode}, see {self.cfg.log_file}")
                if await self._serves_alias(http):
                    return
                if time.monotonic() > deadline:
                    raise BackendError(f"llama-server not ready after {self.cfg.load_timeout:.0f} s")
                await asyncio.sleep(0.05)

    async def _serves_alias(self, http: aiohttp.ClientSession) -> bool:
        try:
            async with http.get(f"{self.base_url}/v1/models") as r:
                if r.status != 200:
                    return False
                models = await r.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return False
        data = models.get("data") if isinstance(models, dict) else None
        if not isinstance(data, list):
            return False
        return any(
            isinstance(m, dict) and (m.get("id") == self.alias or self.alias in _listed(m.get("aliases")))
            for m in data
        )

    async def exited(self) -> int:
        """Waits until the running child exits on its own; returns its exit code."""
        return await self.proc.wait()

    async def stop(self) -> None:
        try:
            await self._terminate()
        finally:
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None

    async def _terminate(self) -> None:
        if self._spawning is not None:
            await asyncio.wait({self._spawning})
        proc, self.proc = self.proc, None
        if proc is None:
            return
        pgid = proc.pid
        _signal_group(pgid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), KILL_GRACE_SECONDS)
        except asyncio.TimeoutError:
            log.warning("llama-server pid %d ignored SIGTERM, killing", pgid)
        _signal_group(pgid, signal.SIGKILL)
        await proc.wait()
        _live_groups.discard(pgid)
        log.info("llama-server pid %d stopped", pgid)
