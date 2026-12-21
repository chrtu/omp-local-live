"""One live call: the WebRTC peer, the model child, omp's sideband socket and the conversation."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import Coroutine

from aiohttp import WSMsgType, web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError

from .audio import InboundAudio, OutboundTrack, SileroVad, TurnDetector
from .backend import BackendError, LlamaServer
from .config import Config
from .conversation import Conversation
from .tts import check_default_backend

log = logging.getLogger(__name__)

# A close step still running after this is abandoned, so the one call slot always comes free again.
CLOSE_STEP_SECONDS = 5.0
# How long the close waits for omp to read the error that caused it.
REPORT_SECONDS = 1.0


class CallClosed(RuntimeError):
    pass


class Call:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.id = f"rtc_{secrets.token_hex(12)}"
        self.backend = LlamaServer(cfg.backend)
        self.pc: RTCPeerConnection | None = None
        self.out = OutboundTrack()
        self.ws: web.WebSocketResponse | None = None
        self._ws_transport: asyncio.Transport | None = None
        self.conversation: Conversation | None = None
        self.closing = False
        self.closed = asyncio.Event()
        self.tasks: set[asyncio.Task] = set()
        self._ws_timer: asyncio.TimerHandle | None = None
        self._teardown: asyncio.Task | None = None
        self._detector: TurnDetector | None = None
        self._audio_seen = False
        self.ready = False

    async def start(self, offer_sdp: str) -> str:
        """Loads the model, then answers the SDP offer. Shielded: a cancelled caller leaves teardown to `close`."""
        # The caller's SDP check runs before this; a close during it must stop the setup from starting.
        if self.closing:
            raise CallClosed(f"call {self.id} closed before setup")
        setup = self._spawn(self._setup(offer_sdp), "setup")
        return await asyncio.shield(setup)

    async def _setup(self, offer_sdp: str) -> str:
        check_default_backend(self.cfg)
        # Before the model child spawns: a broken VAD model must not cost a llama-server launch.
        self._detector = self._make_detector()
        await self.backend.start()
        self._spawn(self._watch_model(), "model watch")
        # local only: no STUN servers (aiortc's default STUN lookup would delay the answer by seconds)
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pc.on("track", self._on_track)
        self.pc.on("connectionstatechange", self._on_connection_state)
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
        self.pc.addTrack(self.out)
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        self._ws_timer = asyncio.get_running_loop().call_later(self.cfg.server.ws_connect_timeout, self._ws_timeout)
        self.ready = True
        return self.pc.localDescription.sdp

    def _make_detector(self) -> TurnDetector:
        v = self.cfg.vad
        try:
            vad = SileroVad(v.model)
        except Exception as e:
            raise BackendError(f"VAD model unusable: {v.model}: {e}") from e
        return TurnDetector(vad, v.threshold, v.neg_threshold, v.min_speech_ms, v.silence_ms, v.preroll_ms, v.early_ms)

    def reconfigure(self, cfg: Config) -> None:
        """Applies cfg to this call, or changes nothing: what can fail is built before anything is swapped in, and
        self.cfg is assigned last. Settings read at setup (backend, ws_connect_timeout) are not re-read."""
        rebuilt = self.conversation.prepare(cfg) if self.conversation is not None else None
        if self._detector is not None:
            v = cfg.vad
            self._detector.reconfigure(v.threshold, v.neg_threshold, v.min_speech_ms, v.silence_ms, v.preroll_ms, v.early_ms)
        if rebuilt is not None:
            self.conversation.apply(rebuilt)
        self.cfg = cfg

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self.tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is None:
            return
        log.error("call %s: %s failed", self.id, task.get_name(), exc_info=error)
        if not self.closing:
            self._spawn(self._fail(f"{task.get_name()} failed"), "failure report")

    async def _watch_model(self) -> None:
        code = await self.backend.exited()
        log.error("call %s: llama-server exited with code %d, see %s", self.id, code, self.cfg.backend.log_file)
        await self._fail("the voice model stopped")

    async def _fail(self, reason: str) -> None:
        await self._report(reason)
        await self.close(reason)

    async def _report(self, reason: str) -> None:
        """Tells omp why the call ends."""
        event = {"type": "error", "error": {"type": "server_error", "message": f"local live bridge: {reason}"}}
        await self._step("reporting the error", self.emit(event), REPORT_SECONDS)

    def _connected(self) -> bool:
        return self.ws is not None and self.pc.connectionState == "connected"

    def _settle_connect_timer(self) -> None:
        if self._ws_timer and self._connected():
            self._ws_timer.cancel()

    def _ws_timeout(self) -> None:
        if not self._connected():
            log.warning("call %s: not connected %.0f s after the SDP answer", self.id, self.cfg.server.ws_connect_timeout)
            self._spawn(self.close("connect timeout"), "close")

    def _on_connection_state(self) -> None:
        state = self.pc.connectionState
        log.info("call %s: WebRTC %s", self.id, state)
        if state == "connected":
            self._settle_connect_timer()
        if state in ("failed", "closed"):
            self._spawn(self.close(f"WebRTC {state}"), "close")

    def _on_track(self, track) -> None:
        if track.kind != "audio":
            return
        if self._audio_seen:
            self._spawn(self._fail("second audio track"), "failure report")
            return
        self._audio_seen = True
        self._spawn(self._read_audio(track), "audio reader")

    async def _read_audio(self, track) -> None:
        inbound = InboundAudio()
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            conv = self.conversation
            if conv is None or not conv.started:
                continue
            for kind, value in self._detector.feed(inbound.convert(frame)):
                if kind == "start":
                    conv.speech_started(value)
                elif kind == "audio":
                    conv.audio(value)
                elif kind == "speech":
                    conv.speech_progress(value)
                elif kind == "pause":
                    conv.speech_paused()
                elif kind == "resume":
                    conv.speech_resumed()
                elif kind == "end":
                    conv.speech_ended()

    async def emit(self, event: dict) -> None:
        ws = self.ws
        if ws is not None and not ws.closed:
            try:
                await ws.send_str(json.dumps(event, ensure_ascii=False))
            except ConnectionError:
                pass

    async def serve_sideband(self, ws: web.WebSocketResponse, transport: asyncio.Transport | None) -> None:
        self.ws, self._ws_transport = ws, transport
        self._settle_connect_timer()
        try:
            async for msg in ws:
                if self.closing:
                    break
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    event = json.loads(msg.data)
                except json.JSONDecodeError:
                    log.warning("call %s: invalid JSON from omp", self.id)
                    continue
                if await self._handle(event):
                    break
        except Exception as e:
            log.exception("call %s failed", self.id)
            await self._report(str(e))
        finally:
            await self.close("sideband closed")

    async def _handle(self, event: dict) -> bool:
        """Handles one omp message; True ends the call."""
        kind = event.get("type")
        if kind == "session.update":
            session = event.get("session") or {}
            if self.conversation is None:
                b = self.backend
                self.conversation = Conversation(self.cfg, b.base_url, b.api_key, self.out, self.emit, lambda reason: self._spawn(self.close(reason), "close"))
                await self.conversation.start(session)
                await self.emit({"type": "session.started", "session": {"id": self.conversation.session_id, "instructions": self.conversation.instructions}})
            else:
                self.conversation.update(session)
                await self.emit({"type": "session.updated", "session": {"id": self.conversation.session_id, "instructions": self.conversation.instructions}})
            return False
        if kind == "session.close":
            return True
        conv = self.conversation
        if conv is None:
            log.warning("call %s: %s before session.update ignored", self.id, kind)
            return False
        text = "".join(c.get("text", "") for c in event.get("content") or [] if isinstance(c, dict))
        if kind == "delegation.context.append":
            conv.delegation_context(event.get("channel"), text, event.get("delegation_item_id", ""))
        elif kind == "session.context.append":
            conv.session_context(event.get("channel"), text)
        elif kind == "response.speak":
            if event.get("text"):
                conv.response_speak(event["text"])
        elif kind == "session.state.update":
            conv.state_update(event.get("state") or "")
        else:
            log.debug("call %s: ignoring %s", self.id, kind)
        return False

    async def _step(self, what: str, step: Coroutine, limit: float) -> bool:
        """Runs one step of ending the call; False when it did not finish cleanly within `limit` seconds. It runs as its
        own task, so a step that hangs or is cancelled from inside (aiohttp cancels all waiters on a blocked socket
        together) cannot skip the steps after it."""
        task = asyncio.create_task(step)
        done, _ = await asyncio.wait({task}, timeout=limit)
        if not done:
            task.cancel()
            log.error("call %s: %s took over %.0f s, abandoned", self.id, what, limit)
            return False
        error = None if task.cancelled() else task.exception()
        if task.cancelled() or error is not None:
            log.error("call %s: %s failed", self.id, what, exc_info=error)
            return False
        return True

    async def _end_conversation(self) -> None:
        try:
            self.out.stop()  # first, so nothing queued plays on while the rest closes
        finally:
            if self.conversation is not None:
                await self.conversation.close()

    async def close(self, reason: str) -> None:
        if self._teardown is None:
            self.closing = True
            self.ready = False
            self._teardown = asyncio.create_task(self._teardown_all(reason), name="call teardown")
        # Shielded: a cancelled closer leaves the one teardown running, and every closer waits for it.
        await asyncio.shield(self._teardown)

    async def _teardown_all(self, reason: str) -> None:
        try:
            log.info("call %s closing: %s", self.id, reason)
            if self._ws_timer:
                self._ws_timer.cancel()
            # Finished tasks are left to `_finished`, which retrieves their exceptions.
            running = [t for t in self.tasks if not t.done()]
            for task in running:
                task.cancel()
            if running:
                await asyncio.wait(running)
            await self._step("closing the conversation", self._end_conversation(), CLOSE_STEP_SECONDS)
            # Before the peer and the socket, which depend on omp: a stuck client must not keep the model in memory.
            await self._step("stopping the model", self.backend.stop(), CLOSE_STEP_SECONDS)
            if self.pc is not None:
                await self._step("closing the peer connection", self.pc.close(), CLOSE_STEP_SECONDS)
            if self.ws is not None and not self.ws.closed:
                closed = await self._step("closing the sideband socket", self.ws.close(), CLOSE_STEP_SECONDS)
                if not closed and self._ws_transport is not None:
                    self._ws_transport.abort()  # unread data would keep the connection and its handler open
        finally:
            self.closed.set()
            log.info("call %s closed", self.id)
