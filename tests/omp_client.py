"""Acts as omp's live client against a custom live endpoint: WebRTC offer, call_id sideband, session.update."""

from __future__ import annotations

import asyncio
import fractions
import hashlib
import json
import subprocess
import time
from pathlib import Path

import aiohttp
import av
import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack

RATE = 48000
FRAME = RATE // 50
CACHE = Path(__file__).parent / ".cache"
INSTRUCTIONS = "You are the voice of a coding assistant. Keep answers short."
SILENCE_RMS = 0.01


def speech(text: str, voice: str) -> np.ndarray:
    """macOS `say` rendered to 48 kHz mono int16, cached."""
    CACHE.mkdir(exist_ok=True)
    key = f"{voice}-{hashlib.sha1(text.encode()).hexdigest()[:12]}"
    raw = CACHE / f"{key}.pcm"
    if not raw.exists():
        aiff = CACHE / f"{key}.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-f", "s16le", "-ac", "1", "-ar", str(RATE), str(raw)], check=True)
        aiff.unlink()
    return np.frombuffer(raw.read_bytes(), np.int16)


class MicTrack(MediaStreamTrack):
    """Paced 20 ms frames: queued speech, silence otherwise. Records when the last speech frame went out."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self.queue = np.zeros(0, np.int16)
        self.speech_end_at: float | None = None
        self.done = asyncio.Event()
        self.done.set()
        self._start: float | None = None
        self._pts = 0

    def play(self, pcm: np.ndarray) -> None:
        loud = np.nonzero(np.abs(pcm) > 0.02 * 32768)[0]
        self._last_loud = len(self.queue) + (loud[-1] if len(loud) else 0)
        self.queue = np.concatenate([self.queue, pcm])
        self.speech_end_at = None
        self.done.clear()

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._pts += FRAME
            wait = self._start + self._pts / RATE - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        chunk = self.queue[:FRAME]
        if len(chunk):
            if self._last_loud < FRAME and self.speech_end_at is None:
                self.speech_end_at = time.monotonic()
            self._last_loud -= len(chunk)
            self.queue = self.queue[FRAME:]
            if not len(self.queue):
                self.done.set()
        data = np.zeros(FRAME, np.int16)
        data[: len(chunk)] = chunk
        frame = av.AudioFrame.from_ndarray(data[None, :], format="s16", layout="mono")
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        return frame


class OmpClient:
    def __init__(self, base_url: str, strip_candidates: bool = True):
        self.base = base_url.rstrip("/")
        self.strip_candidates = strip_candidates
        self.events: list[tuple[float, dict]] = []
        self.audible: list[float] = []  # arrival times of non-silent remote frames
        self.received: list[tuple[float, np.ndarray]] = []  # (arrival, 16 kHz mono int16) of every remote frame
        self.mic = MicTrack()
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # aiortc's default asks a public STUN server
        self.http = aiohttp.ClientSession()
        self.ws: aiohttp.ClientWebSocketResponse | None = None
        self.call_id: str | None = None
        self.post_seconds: float | None = None
        self._new_event = asyncio.Condition()
        self._tasks: list[asyncio.Task] = []

    async def connect(self, instructions: str = INSTRUCTIONS, voice: str | None = None) -> None:
        self.pc.addTrack(self.mic)
        self.pc.createDataChannel("oai-events")
        self.pc.on("track", lambda track: self._tasks.append(asyncio.create_task(self._listen(track))))
        await self.pc.setLocalDescription(await self.pc.createOffer())
        offer = self.pc.localDescription.sdp
        if self.strip_candidates:
            # omp's native peer may send its offer before gathering; the server must learn candidates from checks
            offer = "".join(l for l in offer.splitlines(keepends=True) if not l.startswith(("a=candidate", "a=end-of-candidates")))
        t0 = time.monotonic()
        async with self.http.post(f"{self.base}/realtime/calls", data=offer, headers={"Content-Type": "application/sdp"}) as r:
            body = await r.text()
            if r.status >= 300:
                raise RuntimeError(f"signaling failed ({r.status}): {body}")
            self.call_id = r.headers["Location"].rstrip("/").rsplit("/", 1)[-1]
        self.post_seconds = time.monotonic() - t0
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=body, type="answer"))
        ws_url = self.base.replace("http://", "ws://") + f"/realtime?call_id={self.call_id}"
        self.ws = await self.http.ws_connect(ws_url, max_msg_size=0)
        self._tasks.append(asyncio.create_task(self._read_ws()))
        session = {"type": "realtime", "instructions": instructions, "delegation": {"type": "client"}}
        if voice:
            session["audio"] = {"output": {"voice": voice}}
        await self.send({"type": "session.update", "session": session})

    async def send(self, event: dict) -> None:
        await self.ws.send_str(json.dumps(event))

    async def _read_ws(self) -> None:
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                async with self._new_event:
                    self.events.append((time.monotonic(), json.loads(msg.data)))
                    self._new_event.notify_all()

    async def _listen(self, track) -> None:
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            now = time.monotonic()
            pcm = frame.to_ndarray().astype(np.float32).reshape(-1, len(frame.layout.channels)).mean(axis=1) / 32768
            if np.sqrt(np.mean(pcm**2)) > SILENCE_RMS:
                self.audible.append(now)
            mono16k = pcm[: len(pcm) // 3 * 3].reshape(-1, 3).mean(axis=1) if frame.sample_rate == RATE else pcm
            self.received.append((now, (mono16k * 32767).astype(np.int16)))

    async def wait_for(self, kind: str, since: float = 0.0, timeout: float = 60.0, pred=lambda e: True) -> tuple[float, dict]:
        deadline = time.monotonic() + timeout
        async with self._new_event:
            while True:
                for t, e in self.events:
                    if t >= since and e.get("type") == kind and pred(e):
                        return t, e
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"no {kind} within {timeout:.0f} s; got {[e.get('type') for _, e in self.events if _ >= since]}")
                try:
                    await asyncio.wait_for(self._new_event.wait(), remaining)
                except asyncio.TimeoutError:
                    pass

    def of(self, kind: str, since: float = 0.0) -> list[dict]:
        return [e for t, e in self.events if t >= since and e.get("type") == kind]

    async def say(self, text: str, voice: str) -> float:
        """Plays speech into the call; returns the time its last loud frame was sent."""
        self.mic.play(speech(text, voice))
        await self.mic.done.wait()
        return self.mic.speech_end_at or time.monotonic()

    def audio_between(self, start: float, end: float) -> bytes:
        """Received speech as 16 kHz mono PCM16."""
        return b"".join(a.tobytes() for t, a in self.received if start < t <= end)

    def first_audio_after(self, t: float) -> float | None:
        return next((a for a in self.audible if a > t), None)

    async def __aenter__(self) -> "OmpClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def close(self, graceful: bool = True) -> None:
        if self.http.closed:
            return
        if graceful and self.ws is not None and not self.ws.closed:
            await self.send({"type": "session.close"})
        for task in self._tasks:
            task.cancel()
        if self.ws is not None:
            await self.ws.close()
        await self.pc.close()
        await self.http.close()
