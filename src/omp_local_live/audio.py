from __future__ import annotations

import asyncio
import collections
import fractions
import time
from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import onnxruntime as ort
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack

VAD_RATE = 16000
VAD_WINDOW = 512  # 32 ms at 16 kHz, the window Silero v5 takes
VAD_CONTEXT = 64

OUT_RATE = 24000  # LFM3 speech output; aiortc's Opus encoder resamples to 48 kHz
OUT_FRAME = OUT_RATE // 50  # 20 ms
PCM_QUEUE_SECONDS = 2
OUT_QUEUE_BYTES = PCM_QUEUE_SECONDS * OUT_RATE * 2


class SileroVad:
    def __init__(self, model: Path):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(VAD_CONTEXT, np.float32)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate([self.context, window])[None, :]
        prob, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": np.array(VAD_RATE, np.int64)})
        self.context = window[-VAD_CONTEXT:]
        return float(prob[0, 0])


def _windows(ms: int) -> int:
    return ms * VAD_RATE // 1000 // VAD_WINDOW


def _timing(min_speech_ms: int, silence_ms: int, early_ms: int) -> tuple[int, int, int]:
    min_silence = max(1, _windows(silence_ms))
    return max(1, _windows(min_speech_ms)), min_silence, max(1, min(_windows(early_ms), min_silence - 1))


class TurnDetector:
    """Silero VAD with hysteresis: reports speech start (after min_speech_ms) and end (after silence_ms)."""

    def __init__(self, vad: SileroVad, threshold: float, neg_threshold: float, min_speech_ms: int, silence_ms: int, preroll_ms: int, early_ms: int):
        self.vad = vad
        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.min_speech, self.min_silence, self.early_silence = _timing(min_speech_ms, silence_ms, early_ms)
        self.preroll_windows = max(1, _windows(preroll_ms))
        self.preroll = collections.deque(maxlen=self.preroll_windows + self.min_speech)
        self.next_timing: tuple[int, int, int] | None = None  # timing for the next utterance boundary
        self.pending = np.zeros(0, np.float32)
        self.speaking = False  # a confirmed user turn is open
        self.candidate = 0  # consecutive speech windows before confirmation
        self.silence = 0
        self.speech_windows = 0  # speech windows in the open turn, for barge-in

    def reconfigure(self, threshold: float, neg_threshold: float, min_speech_ms: int, silence_ms: int, preroll_ms: int, early_ms: int) -> None:
        """Thresholds and preroll apply from the next window. Timing waits for the open turn to end, so a turn
        ends on the timing it started with."""
        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.preroll_windows = max(1, _windows(preroll_ms))
        self._resize_preroll()
        timing = _timing(min_speech_ms, silence_ms, early_ms)
        if self.speaking:
            self.next_timing = timing
        else:
            self._apply_timing(timing)

    def _apply_timing(self, timing: tuple[int, int, int]) -> None:
        self.next_timing = None
        self.min_speech, self.min_silence, self.early_silence = timing
        self._resize_preroll()

    def _resize_preroll(self) -> None:
        self.preroll = collections.deque(self.preroll, maxlen=self.preroll_windows + self.min_speech)

    def feed(self, samples: np.ndarray):
        """Yields events for 16 kHz float samples: ("start", preroll_pcm16), ("audio", pcm16), ("speech", ms of
        speech so far), ("pause", None) after early_ms of silence, ("resume", None) when speech follows a pause,
        and ("end", None) after silence_ms."""
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= VAD_WINDOW:
            window, self.pending = self.pending[:VAD_WINDOW], self.pending[VAD_WINDOW:]
            prob = self.vad(window)
            pcm = (np.clip(window, -1, 1) * 32767).astype(np.int16).tobytes()
            if not self.speaking:
                self.preroll.append(pcm)
                self.candidate = self.candidate + 1 if prob >= self.threshold else 0
                if self.candidate >= self.min_speech:
                    self.speaking = True
                    self.silence = 0
                    self.speech_windows = self.candidate
                    yield "start", b"".join(self.preroll)
                    self.preroll.clear()
                continue
            yield "audio", pcm
            if prob < self.neg_threshold:
                self.silence += 1
                if self.silence == self.early_silence:
                    yield "pause", None
                if self.silence >= self.min_silence:
                    self.speaking = False
                    self.candidate = 0
                    if self.next_timing is not None:
                        self._apply_timing(self.next_timing)
                    yield "end", None
            else:
                if self.silence >= self.early_silence:
                    yield "resume", None
                self.silence = 0
                if prob >= self.threshold:
                    self.speech_windows += 1
                    yield "speech", self.speech_windows * VAD_WINDOW * 1000 // VAD_RATE


class InboundAudio:
    """Converts decoded WebRTC frames (48 kHz Opus, any layout) to 16 kHz mono float32."""

    def __init__(self):
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=VAD_RATE)

    def convert(self, frame: av.AudioFrame) -> np.ndarray:
        out = [f.to_ndarray().reshape(-1) for f in self.resampler.resample(frame)]
        if not out:
            return np.zeros(0, np.float32)
        return np.concatenate(out).astype(np.float32) / 32768.0


class SpeechTempo:
    """Speeds up streamed 24 kHz mono PCM16 speech without changing its pitch (ffmpeg's atempo)."""

    def __init__(self, speed: float):
        graph = av.filter.Graph()
        self.src = graph.add_abuffer(format="s16", sample_rate=OUT_RATE, layout="mono", time_base=fractions.Fraction(1, OUT_RATE))
        tempo = graph.add("atempo", str(speed))
        self.sink = graph.add("abuffersink")
        self.src.link_to(tempo)
        tempo.link_to(self.sink)
        graph.configure()
        self.pts = 0

    def feed(self, pcm16: bytes) -> bytes:
        samples = len(pcm16) // 2
        frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
        frame.planes[0].update(pcm16)
        frame.sample_rate = OUT_RATE
        frame.pts = self.pts
        frame.time_base = fractions.Fraction(1, OUT_RATE)
        self.pts += samples
        self.src.push(frame)
        return self._drain()

    def flush(self) -> bytes:
        self.src.push(None)
        return self._drain()

    def _drain(self) -> bytes:
        out = bytearray()
        while True:
            try:
                frame = self.sink.pull()
            except (BlockingIOError, av.EOFError):
                return bytes(out)
            out += bytes(frame.planes[0])[: frame.samples * 2]


class TrackStopped(Exception):
    """The track stopped before accepting all of a push."""


class OutboundTrack(MediaStreamTrack):
    """Paced 20 ms frames of 24 kHz mono speech; silence when nothing is queued.

    Each pushed segment may carry a callback that runs when its first frame goes out, so the caller learns
    what the user has actually heard.
    """

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._segments: collections.deque[list] = collections.deque()  # [bytearray, on_start | None]
        self._start: float | None = None
        self._pts = 0
        self._queued = 0
        self._room = asyncio.Event()
        self._room.set()
        self.drained = asyncio.Event()
        self.drained.set()

    async def push(self, pcm16: bytes, on_start: Callable[[], None] | None = None) -> None:
        if not pcm16:  # no audio, so no start to report: its callback would fire before anything plays
            return
        rest = memoryview(pcm16)
        while rest:
            if self.readyState != "live":
                raise TrackStopped
            room = OUT_QUEUE_BYTES - self._queued
            if room <= 0:
                self._room.clear()
                await self._room.wait()
                continue
            piece, rest = rest[:room], rest[room:]
            self._segments.append([bytearray(piece), on_start])
            on_start = None  # the start is reported by the first piece only
            self._queued += len(piece)
            self.drained.clear()

    def clear(self) -> None:
        self._segments.clear()
        self._queued = 0
        self._room.set()
        self.drained.set()

    def stop(self) -> None:
        super().stop()
        self.clear()  # releases producers and speakers waiting on a track that will never play again

    @property
    def busy(self) -> bool:
        return not self.drained.is_set()

    def _take(self, n_bytes: int) -> bytes:
        out = bytearray()
        while self._segments and len(out) < n_bytes:
            seg = self._segments[0]
            if seg[1] is not None:
                cb, seg[1] = seg[1], None
                cb()
            need = n_bytes - len(out)
            out += seg[0][:need]
            del seg[0][:need]
            if not seg[0]:
                self._segments.popleft()
        self._queued -= len(out)
        if self._queued < OUT_QUEUE_BYTES:
            self._room.set()
        if not self._segments:
            self.drained.set()
        return bytes(out)

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._pts += OUT_FRAME
            wait = self._start + self._pts / OUT_RATE - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        was_busy = self.busy
        data = self._take(OUT_FRAME * 2) if was_busy else b""
        data = data.ljust(OUT_FRAME * 2, b"\0")
        frame = av.AudioFrame(format="s16", layout="mono", samples=OUT_FRAME)
        frame.planes[0].update(data)
        frame.pts = self._pts
        frame.sample_rate = OUT_RATE
        frame.time_base = fractions.Fraction(1, OUT_RATE)
        return frame
