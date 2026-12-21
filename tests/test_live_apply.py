"""Live apply: a changed overrides file reaches the running bridge and call without a restart. A candidate that does not
build keeps the applied settings and is reported in status.json; the call keeps running."""

from __future__ import annotations

import asyncio
import collections
import stat
from pathlib import Path

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from omp_local_live import conversation as conversation_mod
from omp_local_live import server as server_mod
from omp_local_live.audio import VAD_WINDOW, OutboundTrack, TurnDetector
from omp_local_live.call import Call
from omp_local_live.config import Config, ConfigError, read_overrides
from omp_local_live.conversation import Conversation
from omp_local_live.server import Bridge, ConfigSource
from omp_local_live.status import read_status, write_status
from omp_local_live.text import spoken

PORTS = frozenset({18765})


def test_status_directory_is_private_even_when_it_already_existed(tmp_path):
    state = tmp_path / "state"
    write_status(state, {"revision": 1})
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    state.chmod(0o755)
    write_status(state, {"revision": 2})
    assert stat.S_IMODE(state.stat().st_mode) == 0o700


class ScriptedVad:
    def __init__(self):
        self.probs: collections.deque[float] = collections.deque()

    def __call__(self, window):
        return self.probs.popleft()


def make_detector(**kw) -> TurnDetector:
    args = dict(threshold=0.5, neg_threshold=0.35, min_speech_ms=32, silence_ms=64, preroll_ms=32, early_ms=32)
    args.update(kw)
    return TurnDetector(ScriptedVad(), **args)


def step(det: TurnDetector, prob: float, amp: float = 0.0) -> list[str]:
    det.vad.probs.append(prob)
    return [kind for kind, _ in det.feed(np.full(VAD_WINDOW, amp, np.float32))]


def pcm(amp: float) -> bytes:
    return (np.clip(np.full(VAD_WINDOW, amp, np.float32), -1, 1) * 32767).astype(np.int16).tobytes()


def make_conversation(cfg: Config) -> Conversation:
    async def emit(event: dict) -> None:
        pass

    return Conversation(cfg, "http://127.0.0.1:1", "key", OutboundTrack(), emit, lambda reason: None)


def candidate(barge_in_ms: int) -> Config:
    cfg = Config()
    cfg.vad.barge_in_ms = barge_in_ms
    return cfg


class Source:
    """A ConfigSource whose load returns or raises what the test sets in `result`."""

    def __init__(self, state: Path):
        self.state = state
        self.result: tuple[Config, int] | Exception = (Config(), 0)
        self.source = ConfigSource(self.load, state)

    def load(self) -> tuple[Config, int]:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class StoredSource(Source):
    """Parses the real overrides file before returning the result, so a nested file fails as it does in the bridge."""

    def load(self) -> tuple[Config, int]:
        read_overrides(self.state)
        return super().load()


class RecordingCall:
    def __init__(self):
        self.applied: list[Config] = []

    def reconfigure(self, cfg: Config) -> None:
        self.applied.append(cfg)


class BrokenCall:
    def reconfigure(self, cfg: Config) -> None:
        raise RuntimeError("detector rebuild failed")


async def wait_until(pred, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        assert loop.time() < deadline, "timed out"
        await asyncio.sleep(0.01)


def test_timing_change_waits_for_the_open_turn_to_end():
    det = make_detector()
    assert step(det, 0.9) == ["start"]
    assert step(det, 0.1) == ["audio", "pause"]

    det.reconfigure(0.5, 0.35, 32, 320, 32, 32)  # 320 ms of silence is 10 windows
    assert step(det, 0.1) == ["audio", "end"]  # the turn ends on the timing it started with
    assert det.min_silence == 10

    assert step(det, 0.9) == ["start"]
    for _ in range(9):
        assert "end" not in step(det, 0.1)
    assert step(det, 0.1) == ["audio", "end"]


def test_thresholds_apply_from_the_next_window():
    det = make_detector()
    det.reconfigure(0.9, 0.35, 32, 64, 32, 32)
    assert step(det, 0.6) == []
    assert step(det, 0.95) == ["start"]


def test_preroll_resize_keeps_the_newest_windows():
    det = make_detector(preroll_ms=96)
    for amp in (0.1, 0.2, 0.3, 0.4):
        step(det, 0.0, amp)

    det.reconfigure(0.5, 0.35, 32, 64, 32, 32)  # 32 ms of preroll: one window
    det.vad.probs.append(0.9)
    [(kind, payload)] = det.feed(np.full(VAD_WINDOW, 0.5, np.float32))
    assert kind == "start"
    assert payload == pcm(0.4) + pcm(0.5)


async def test_call_forwards_settings_to_the_detector_and_the_conversation():
    old = Config()
    call = Call(old)
    det = make_detector()
    call._detector = det
    call.conversation = make_conversation(old)

    cfg = Config()
    cfg.vad.threshold = 0.9
    call.reconfigure(cfg)

    assert call.cfg is cfg
    assert det.threshold == 0.9
    assert call.conversation.cfg is cfg


@pytest.mark.parametrize("failing", ["units", "commands", "detector"])
async def test_failed_call_reconfigure_changes_nothing(monkeypatch, failing):
    old = Config()
    call = Call(old)
    det = make_detector()
    call._detector = det
    conv = make_conversation(old)
    call.conversation = conv
    units, commands = conv.units, conv.commands

    def boom(*args, **kwargs):
        raise RuntimeError(f"{failing} step failed")

    if failing == "units":
        monkeypatch.setattr(conversation_mod, "SpokenUnits", boom)
    elif failing == "commands":
        monkeypatch.setattr(conversation_mod, "CommandSpeech", boom)
    else:
        monkeypatch.setattr(det, "reconfigure", boom)

    cfg = Config()
    cfg.vad.threshold = 0.9
    cfg.conversation.units = {"GB": "gig"}
    cfg.conversation.commands = {"enabled": False}
    with pytest.raises(RuntimeError, match=f"{failing} step failed"):
        call.reconfigure(cfg)

    assert call.cfg is old
    assert conv.cfg is old
    assert conv.units is units
    assert conv.commands is commands
    assert det.threshold == 0.5


async def test_conversation_takes_live_settings_and_keeps_unchanged_helpers():
    conv = make_conversation(Config())
    units, commands = conv.units, conv.commands

    cfg = Config()
    cfg.conversation.speed = 1.5
    cfg.vad.barge_in_ms = 700
    conv.apply(conv.prepare(cfg))

    assert conv.cfg is cfg
    assert conv.units is units
    assert conv.commands is commands


async def test_changed_units_and_fallback_language_reach_the_next_utterance():
    conv = make_conversation(Config())
    before = spoken("5 GB", conv.lang, conv.units)

    cfg = Config()
    cfg.conversation.units = {"GB": "gigabyte"}
    cfg.conversation.fallback_language = "en"
    conv.apply(conv.prepare(cfg))

    after = spoken("5 GB", conv.lang, conv.units)
    assert "gigabyte" in after
    assert after != before
    assert conv.lang == "en"


async def test_changed_command_speech_settings_are_taken_over():
    conv = make_conversation(Config())
    assert conv.commands.enabled

    cfg = Config()
    cfg.conversation.commands = {"enabled": False}
    conv.apply(conv.prepare(cfg))

    assert not conv.commands.enabled


async def test_live_reconfigure_keeps_the_started_route_and_auth_but_takes_the_connect_timeout():
    bridge = Bridge(Config(), PORTS, source=None)
    cfg = Config()
    cfg.server.api_key = "changed-key"
    cfg.server.base_path = "/other"
    cfg.server.ws_connect_timeout = 12.0
    bridge.reconfigure(cfg)

    headers = {"Host": "127.0.0.1:18765", "Content-Type": "application/sdp"}
    async with TestClient(TestServer(bridge.app())) as client:
        started = await client.post("/v1/realtime/calls", data=b"v=0", headers=headers)
        moved = await client.post("/other/realtime/calls", data=b"v=0", headers=headers)
    assert started.status == 400
    assert moved.status == 404
    assert bridge.cfg.server.ws_connect_timeout == 12.0


async def test_a_valid_reload_clears_the_errors_reported_in_status(tmp_path):
    source = Source(tmp_path)
    bridge = Bridge(Config(), PORTS, source=source.source)

    source.result = ConfigError("bad overrides")
    bridge._reload()
    failed = read_status(tmp_path)
    assert failed["overrides_error"] == "bad overrides"
    assert failed["last_error"] == "bad overrides"

    source.result = (candidate(1500), 2)
    bridge._reload()
    recovered = read_status(tmp_path)
    assert recovered["revision"] == 2
    assert recovered["overrides_error"] is None
    assert recovered["last_error"] is None


async def test_failed_candidate_keeps_applied_settings_and_the_live_call(tmp_path):
    source = Source(tmp_path)
    bridge = Bridge(Config(), PORTS, source=source.source)
    call = RecordingCall()
    bridge.call = call

    source.result = (candidate(1000), 2)
    bridge._reload()
    assert bridge.cfg.vad.barge_in_ms == 1000
    assert len(call.applied) == 1

    source.result = ConfigError("conversation.speed out of bounds")
    bridge._reload()
    assert bridge.cfg.vad.barge_in_ms == 1000
    assert len(call.applied) == 1
    status = read_status(tmp_path)
    assert status["revision"] == 2
    assert status["overrides_error"] == "conversation.speed out of bounds"
    assert status["last_error"] == "conversation.speed out of bounds"
    assert status["active_call"] is True


async def test_apply_failure_keeps_the_old_config_and_reports_it(tmp_path):
    source = Source(tmp_path)
    bridge = Bridge(Config(), PORTS, source=source.source)
    source.result = (candidate(1000), 2)
    bridge._reload()

    bridge.call = BrokenCall()
    source.result = (candidate(2000), 3)
    bridge._reload()

    assert bridge.cfg.vad.barge_in_ms == 1000
    status = read_status(tmp_path)
    assert status["revision"] == 2
    assert status["last_error"] == "detector rebuild failed"
    assert status["overrides_error"] is None


async def test_status_file_is_private_and_holds_only_state(tmp_path):
    source = Source(tmp_path)
    bridge = Bridge(Config(), PORTS, source=source.source)
    source.result = (candidate(1000), 4)
    bridge._reload()

    assert stat.S_IMODE((tmp_path / "status.json").stat().st_mode) == 0o600
    status = read_status(tmp_path)
    assert set(status) == {"revision", "applied_at", "last_error", "overrides_error", "active_call"}
    assert status["revision"] == 4
    assert status["last_error"] is None
    assert status["active_call"] is False



async def test_unwritable_status_does_not_hold_the_call_slot(tmp_path):
    state = tmp_path / "state"
    state.write_text("not a directory")  # status.json cannot be written during the first request
    bridge = Bridge(Config(), PORTS, source=Source(state).source)
    headers = {"Host": "127.0.0.1:18765", "Content-Type": "application/sdp"}
    url = f"{bridge.cfg.server.base_path}/realtime/calls"
    async with TestClient(TestServer(bridge.app())) as client:
        first = await client.post(url, data=b"v=0", headers=headers)
        state.unlink()
        second = await client.post(url, data=b"v=0", headers=headers)
    assert first.status == 400
    assert second.status == 400


async def test_watcher_applies_a_changed_overrides_file(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "OVERRIDES_POLL_S", 0.02)
    source = Source(tmp_path)
    source.result = (candidate(1000), 1)
    bridge = Bridge(Config(), PORTS, source=source.source)

    watch = asyncio.create_task(bridge.watch_overrides())
    try:
        await wait_until(lambda: bridge.revision == 1)
        source.result = (candidate(1500), 5)
        (tmp_path / "overrides.toml").write_text("x")
        await wait_until(lambda: bridge.revision == 5)
    finally:
        watch.cancel()

    assert bridge.cfg.vad.barge_in_ms == 1500


async def test_watcher_outlives_a_nested_file_and_a_failing_status_write(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "OVERRIDES_POLL_S", 0.02)

    def failing_write(directory, status):
        raise OSError("no space left on device")

    monkeypatch.setattr(server_mod, "write_status", failing_write)
    source = StoredSource(tmp_path)
    source.result = (candidate(1000), 1)
    bridge = Bridge(Config(), PORTS, source=source.source)

    watch = asyncio.create_task(bridge.watch_overrides())
    try:
        await wait_until(lambda: bridge.revision == 1)
        (tmp_path / "overrides.toml").write_text("x = " + "[" * 500 + "]" * 500 + "\n")
        await wait_until(lambda: bridge.overrides_error is not None)
        assert "nested too deeply" in bridge.overrides_error
        assert bridge.cfg.vad.barge_in_ms == 1000
        assert not watch.done()

        source.result = (candidate(1500), 2)
        (tmp_path / "overrides.toml").unlink()
        await wait_until(lambda: bridge.revision == 2)
    finally:
        watch.cancel()

    assert bridge.cfg.vad.barge_in_ms == 1500
    assert bridge.overrides_error is None
    assert bridge.last_error is None
