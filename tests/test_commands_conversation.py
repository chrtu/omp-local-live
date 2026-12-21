import asyncio
import logging

import pytest

from omp_local_live.commands import CommandSpeech
from omp_local_live.config import Config
from omp_local_live.conversation import Conversation
from omp_local_live.replace import Replacements
from omp_local_live.text import MAX_SPEECH_CHARS, SpokenUnits, speech_chunks


class FakeTrack:
    """Stands in for OutboundTrack: plays nothing and reports each segment's start at once."""

    def __init__(self):
        self.drained = asyncio.Event()
        self.drained.set()
        self.readyState = "live"
        self.busy = False

    async def push(self, pcm16: bytes, on_start=None) -> None:
        if on_start:
            on_start()

    def clear(self) -> None:
        pass


class FakeTts:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []  # (speech, lang) per sentence sent to the backend

    async def speak(self, text: str, lang: str, voice: str | None):
        self.calls.append((text, lang))
        yield b"\x01\x00" * 480


class StallingTts:
    async def speak(self, text: str, lang: str, voice: str | None):
        yield b"\x01\x00" * 480
        await asyncio.Event().wait()


def _conversation(commands: dict | None = None) -> tuple[Conversation, list[dict]]:
    config = Config(replacements=Replacements({}))
    config.conversation.speed = 1.0  # no tempo change, so each pushed chunk reaches the track at once
    if commands is not None:
        config.conversation.commands = commands
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    conv = Conversation(config, "http://127.0.0.1:1", "test-key", FakeTrack(), emit, lambda *_: None)
    conv.tts = FakeTts()
    return conv, events


async def _answer(text: str, commands: dict | None = None) -> tuple[Conversation, list[dict]]:
    conv, events = _conversation(commands)
    await conv._speak(text, [])
    await asyncio.gather(*list(conv.tasks), return_exceptions=True)
    return conv, events


def _spoken(conv: Conversation) -> list[str]:
    return [speech for speech, _ in conv.tts.calls]


def _turn_done(events: list[dict]) -> str:
    return next(e["turn"]["transcript"] for e in events if e["type"] == "turn.done")


async def _until(condition) -> None:
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0)


async def test_inline_command_is_spoken_as_phrase_and_shown_as_text():
    conv, events = await _answer("Use `uv sync` to install.")

    assert _spoken(conv) == ["Use the command shown on screen to install."]
    assert _turn_done(events) == "Use uv sync to install."
    assert [e["item"]["text"] for e in events if e["type"] == "output_transcript.added"][-1] == "Use uv sync to install."


async def test_command_only_sentences_are_one_phrase_and_keep_their_text():
    conv, events = await _answer("`uv sync`. ∫ `uv run pytest`.")

    assert _spoken(conv) == ["The commands are shown on screen."]
    assert _turn_done(events) == "uv sync. uv run pytest."


async def test_connected_commands_are_one_plural_phrase():
    conv, _ = await _answer("Use `git status`, and then `git diff` to check the tree.")

    assert _spoken(conv) == ["Use the commands shown on screen to check the tree."]


async def test_german_answer_uses_german_phrase_and_language():
    conv, events = await _answer("Verwende `git status` und dann `git diff` um den Baum zu prüfen.")

    assert conv.tts.calls == [("Verwende die Kommandos auf dem Bildschirm um den Baum zu prüfen.", "de")]
    assert _turn_done(events) == "Verwende git status und dann git diff um den Baum zu prüfen."


async def test_disabled_speaks_commands_as_text():
    conv, events = await _answer("Use `uv sync` to install.", commands={"enabled": False})

    assert _spoken(conv) == ["Use uv sync to install."]
    assert _turn_done(events) == "Use uv sync to install."


@pytest.mark.parametrize(
    "text",
    [
        "It takes 5 ms and 3.5 GB in total.",
        "Pi is 3.14 and v1.5 GB free.",
        "See https://example.com/docs/run?x=1 for details.",
        "Here is the output:\n```\nuv sync\n```\nDone.",
        "Schritt 3 s und 5 ms.",
    ],
)
async def test_ordinary_text_is_spoken_the_same_with_commands_off(text):
    on_conv, on_events = await _answer(text)
    off_conv, off_events = await _answer(text, commands={"enabled": False})

    assert on_conv.tts.calls == off_conv.tts.calls
    assert on_events == off_events


async def test_barge_in_mid_phrase_reports_the_command_text_heard():
    conv, events = _conversation()
    conv.tts = StallingTts()
    conv._spawn(conv._speak_answers())
    conv.response_speak("Use `uv sync` to install.")
    await _until(lambda: conv.heard)
    conv.interrupt()
    await _until(lambda: any(e["type"] == "turn.interrupted" for e in events))
    await conv.close()

    assert [e for e in events if e["type"] == "turn.interrupted"] == [
        {"type": "turn.interrupted", "heard_text": "Use uv sync to install."}
    ]


def test_speech_stays_within_cap_when_phrases_add_to_a_long_piece():
    cs = CommandSpeech()
    units = SpokenUnits({})
    text = "Use " + ", ".join(["`git status` to check"] * 1000) + "."
    chunks = speech_chunks(
        [text], [False], "en", units, protect=lambda p: cs.spans(p, final=True), measure=lambda p: cs.measure(p, "en", units)
    )
    utterances = cs.render(chunks, units, "en")

    assert len(utterances) > 1
    assert all(len(u.speech) <= MAX_SPEECH_CHARS for u in utterances)


async def test_hard_cut_before_command_only_chunk_joins_without_space():
    conv, events = _conversation()
    heard: list[str] = []
    await conv._speak("a" * 16383 + "`ls -l`. Run `uv sync`.", heard)
    await asyncio.gather(*list(conv.tasks), return_exceptions=True)
    assert _turn_done(events) == "a" * 16383 + "ls -l. Run uv sync."
    assert heard == ["a" * 16383 + "ls -l.", "Run uv sync."]


async def test_info_log_counts_commands_without_their_text(caplog):
    caplog.set_level(logging.INFO, logger="omp_local_live")
    await _answer("Use `uv sync` to install.")

    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert "1 command(s) in answer spoken as phrases" in info
    assert not any("uv sync" in message for message in info)
