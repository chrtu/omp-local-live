import asyncio
from types import SimpleNamespace

import pytest

from omp_local_live.backend import BackendError
from omp_local_live.call import Call
from omp_local_live.config import Config, TtsConfig, TtsProfile, load_config
from omp_local_live.conversation import Conversation
from omp_local_live.tts import LfmTts, make_tts


class FakeLlama:
    def __init__(self):
        self.calls: list[tuple[str, str, str]] = []

    async def tts(self, text, lang, voice):
        self.calls.append((text, lang, voice))
        yield b"\x01\x00"


class FakeBackend:
    def __init__(self):
        self.calls: list[tuple[str, str, str | None]] = []

    async def speak(self, text, lang, voice=None):
        self.calls.append((text, lang, voice))
        yield b"\x01\x00"
        yield b"\x02\x00"


async def collect(stream):
    return [chunk async for chunk in stream]


async def test_lfm_tts_uses_the_call_voice_over_the_default():
    llama = FakeLlama()
    await collect(LfmTts(llama, "female").speak("Hallo", "de", "male"))
    assert llama.calls == [("Hallo", "de", "male")]


async def test_lfm_tts_falls_back_to_the_default_voice():
    llama = FakeLlama()
    await collect(LfmTts(llama, "female").speak("Hallo", "de"))
    assert llama.calls == [("Hallo", "de", "female")]


async def test_default_profile_speaks_with_the_conversation_voice():
    cfg = Config()
    cfg.conversation.voice = "male"
    llama = FakeLlama()
    await collect(make_tts(cfg, llama).speak("Hallo", "de"))
    assert llama.calls == [("Hallo", "de", "male")]


class FakeLlamaServer:
    def __init__(self):
        self.started = False

    async def start(self):
        self.started = True


async def test_unavailable_default_refuses_the_call_before_llama_starts():
    cfg = Config()
    cfg.tts = TtsConfig(
        default="big", profiles={"big": TtsProfile(backend="mlx", model="m", command=["/x"], voice="af_heart")}
    )
    call = Call(cfg)
    server = FakeLlamaServer()
    call.backend = server
    with pytest.raises(BackendError) as refused:
        await call.start("v=0\r\n")
    assert not server.started
    assert call.pc is None
    assert "tts.default 'big' selects backend 'mlx'" in str(refused.value)
    assert '"lfm3"' in str(refused.value)


async def test_profile_voice_beats_the_conversation_voice(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[conversation]\nvoice = "male"\n\n[tts.profiles.lfm3]\nbackend = "lfm3"\nvoice = "female"\n')
    llama = FakeLlama()
    await collect(make_tts(load_config(path), llama).speak("Hallo", "de"))
    assert llama.calls == [("Hallo", "de", "female")]


def make_out():
    pushed: list[bytes] = []
    drained = asyncio.Event()
    drained.set()

    async def push(pcm: bytes, on_start=None) -> None:
        pushed.append(pcm)

    return SimpleNamespace(push=push, drained=drained, readyState="live"), pushed


async def emit(event):
    pass


def make_conversation(backend):
    cfg = Config()
    cfg.conversation.speed = 1.0  # no tempo change, so the PCM reaches the track unchanged
    out, pushed = make_out()
    return Conversation(cfg, "http://127.0.0.1:1", "test-key", out, emit, lambda reason: None, tts=backend), pushed


async def test_speak_sends_the_text_language_and_omp_voice_to_the_backend():
    backend = FakeBackend()
    conv, pushed = make_conversation(backend)
    conv.update({"audio": {"output": {"voice": "Male"}}})
    await conv._speak("Das Wetter ist heute schön.", [])
    assert backend.calls == [("Das Wetter ist heute schön.", "de", "male")]
    assert pushed == [b"\x01\x00", b"\x02\x00"]


async def test_speak_passes_no_voice_when_omp_sent_an_unknown_one():
    backend = FakeBackend()
    conv, _ = make_conversation(backend)
    conv.update({"audio": {"output": {"voice": "robot"}}})
    await conv._speak("The weather is nice today.", [])
    assert backend.calls == [("The weather is nice today.", "en", None)]
