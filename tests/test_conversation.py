import asyncio
import gc
import time
from types import SimpleNamespace

import pytest

from omp_local_live import conversation as conversation_module
from omp_local_live.audio import OUT_QUEUE_BYTES, OutboundTrack
from omp_local_live.config import Config
from omp_local_live.conversation import (
    BACKEND_FAILURES_TO_CLOSE,
    MAX_MESSAGE_BYTES,
    MAX_QUEUED_ANSWERS,
    MAX_TURN_BYTES,
    MAX_TURN_TEXT_BYTES,
    Conversation,
    Turn,
)
from omp_local_live.replace import Replacements

TRANSCRIPTION_FAILED = {"type": "error", "error": {"type": "server_error", "message": "transcription failed"}}
SYNTHESIS_FAILED = {"type": "error", "error": {"type": "server_error", "message": "speech synthesis failed"}}


def _conversation() -> tuple[Conversation, SimpleNamespace]:
    rec = SimpleNamespace(events=[], closed=[], cleared=[])

    async def emit(event: dict) -> None:
        rec.events.append(event)

    async def push(pcm16: bytes, on_start=None) -> None:
        if on_start:
            on_start()

    drained = asyncio.Event()
    drained.set()
    out = SimpleNamespace(busy=False, clear=lambda: rec.cleared.append(True), push=push, drained=drained, readyState="live")
    conv = Conversation(Config(replacements=Replacements({})), "http://127.0.0.1:1", "test-key", out, emit, rec.closed.append)
    return conv, rec


def _delegations(events: list[dict]) -> list[str]:
    return [e["item"]["content"][0]["text"] for e in events if e["type"] == "delegation.created"]


def _end_utterance(conv: Conversation) -> None:
    conv.utterance = bytearray(b"\x00\x00")
    conv.speech_ended()


async def _settle(conv: Conversation) -> None:
    await asyncio.gather(*list(conv.tasks), return_exceptions=True)


async def _until(condition) -> None:
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0)


def _transcriber(*outcomes: str | Exception) -> SimpleNamespace:
    queue = list(outcomes)

    async def transcribe(pcm16: bytes) -> str:
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return SimpleNamespace(transcribe=transcribe)


async def _stalled_transcribe(pcm16: bytes) -> str:
    await asyncio.sleep(3600)
    return ""


async def _tts_down(text: str, lang: str, voice: str | None):
    raise RuntimeError("tts down")
    yield b""  # makes this an async generator, like the real backend


async def _tts_stalls(text: str, lang: str, voice: str | None):
    await asyncio.sleep(3600)
    yield b""


async def _tts_speaks_only_old(text: str, lang: str, voice: str | None):
    if text.startswith("Old"):
        yield b"\x01\x00"


def _pending_turn(conv: Conversation) -> tuple[Turn, asyncio.Future]:
    transcript = asyncio.get_running_loop().create_future()
    turn = Turn(ended_at=time.monotonic(), transcript=transcript)
    conv.turns.append(turn)
    return turn, transcript


async def test_turns_are_delegated_in_the_order_they_ended():
    conv, rec = _conversation()
    first, first_transcript = _pending_turn(conv)
    second, second_transcript = _pending_turn(conv)
    tasks = [asyncio.create_task(conv._user_turn(first)), asyncio.create_task(conv._user_turn(second))]

    second_transcript.set_result("Second request.")
    await asyncio.sleep(0)
    first_transcript.set_result("First request.")
    await asyncio.gather(*tasks)

    assert _delegations(rec.events) == ["First request.", "Second request."]


async def test_an_earlier_answer_starting_does_not_drop_a_pending_turn():
    conv, rec = _conversation()
    turn, transcript = _pending_turn(conv)
    task = asyncio.create_task(conv._user_turn(turn))

    conv._on_sentence_start("Earlier answer.", [], False)()
    transcript.set_result("Newer request.")
    await task

    assert _delegations(rec.events) == ["Newer request."]


@pytest.mark.parametrize("failures", [BACKEND_FAILURES_TO_CLOSE, BACKEND_FAILURES_TO_CLOSE + 1])
async def test_concurrent_backend_failures_close_the_call_once(failures: int):
    conv, rec = _conversation()
    release = asyncio.Event()

    async def emit(event: dict) -> None:
        await release.wait()

    conv.emit = emit
    tasks = [asyncio.create_task(conv._backend_failed("transcription")) for _ in range(failures)]
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(*tasks)

    assert len(rec.closed) == 1


async def test_a_blocked_error_event_does_not_hold_the_close_request():
    conv, rec = _conversation()

    async def emit(event: dict) -> None:
        await asyncio.Event().wait()

    conv.emit = emit
    failing = [asyncio.create_task(conv._backend_failed("transcription")) for _ in range(BACKEND_FAILURES_TO_CLOSE)]
    await _until(lambda: rec.closed)
    for task in failing:
        task.cancel()
    await asyncio.gather(*failing, return_exceptions=True)

    assert len(rec.closed) == 1


async def test_a_later_failure_streak_does_not_request_the_close_again():
    conv, rec = _conversation()
    failures = [RuntimeError("down") for _ in range(BACKEND_FAILURES_TO_CLOSE)]
    conv.llama = _transcriber(*failures, "Recovered request.", *failures)
    for _ in range(2 * BACKEND_FAILURES_TO_CLOSE + 1):
        _end_utterance(conv)
        await _settle(conv)

    assert len(rec.closed) == 1


async def test_a_failed_transcription_reports_an_error_and_delegates_nothing():
    conv, rec = _conversation()
    conv.llama = _transcriber(RuntimeError("backend returned 500"))
    _end_utterance(conv)
    await _settle(conv)

    assert rec.events == [TRANSCRIPTION_FAILED]


async def test_a_stalled_transcription_fails_at_its_deadline(monkeypatch):
    monkeypatch.setattr(conversation_module, "ASR_TIMEOUT_S", 0.01)
    conv, rec = _conversation()
    conv.llama = SimpleNamespace(transcribe=_stalled_transcribe)
    _end_utterance(conv)
    await _settle(conv)

    assert rec.events == [TRANSCRIPTION_FAILED]


async def test_a_failed_speculative_transcription_is_retried_on_the_whole_utterance():
    conv, rec = _conversation()
    conv.llama = _transcriber(RuntimeError("transient"), "Retried request.")
    conv.utterance = bytearray(b"\x00\x00")
    conv.speech_paused()
    conv.speech_ended()
    await _settle(conv)

    assert _delegations(rec.events) == ["Retried request."]
    assert not any(e["type"] == "error" for e in rec.events)


async def test_consecutive_transcription_failures_close_the_call():
    conv, rec = _conversation()
    conv.llama = _transcriber(*(RuntimeError("down") for _ in range(BACKEND_FAILURES_TO_CLOSE)))
    for _ in range(BACKEND_FAILURES_TO_CLOSE - 1):
        _end_utterance(conv)
        await _settle(conv)
    assert rec.closed == []

    _end_utterance(conv)
    await _settle(conv)
    assert len(rec.closed) == 1


async def test_a_reply_with_nothing_to_speak_keeps_the_failure_streak():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_down)
    for _ in range(BACKEND_FAILURES_TO_CLOSE - 1):
        await conv._backend_failed("transcription")
    conv._spawn(conv._speak_answers())
    conv.response_speak("```\nprint(1)\n```")
    await _until(lambda: conv.speaker is not None)
    await asyncio.wait({conv.speaker})
    for _ in range(5):  # lets the answer worker observe the finished speaker
        await asyncio.sleep(0)
    await conv._backend_failed("transcription")
    await conv.close()

    assert SYNTHESIS_FAILED not in rec.events
    assert len(rec.closed) == 1


async def test_a_failed_reply_reports_an_error_and_drops_its_queued_audio():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_down)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await _until(lambda: rec.events)
    await conv.close()

    assert rec.events == [SYNTHESIS_FAILED]
    assert rec.cleared == [True]


async def test_speech_past_the_cap_is_cut_and_transcribed_at_the_cap():
    conv, rec = _conversation()
    heard: list[int] = []

    async def transcribe(pcm16: bytes) -> str:
        heard.append(len(pcm16))
        return "Long request."

    conv.llama = SimpleNamespace(transcribe=transcribe)
    conv.utterance = bytearray()
    conv.audio(bytes(MAX_TURN_BYTES + 1000))
    await _settle(conv)

    assert heard == [MAX_TURN_BYTES]
    assert conv.utterance == bytearray(1000)  # the speech past the cap opens the next turn, not dropped
    assert _delegations(rec.events) == ["Long request."]


async def test_seventy_seconds_of_speech_is_two_turns_and_an_answer_waits_for_the_user():
    conv, rec = _conversation()
    spoken: list[str] = []
    transcripts = iter(["First part.", "Continuation."])

    async def transcribe(pcm16: bytes) -> str:
        return next(transcripts)

    class Tts:
        async def speak(self, text: str, lang: str, voice: str | None):
            spoken.append(text)
            yield b"\x00\x00"

    conv.llama = SimpleNamespace(transcribe=transcribe)
    conv.tts = Tts()
    conv.started = True
    conv._spawn(conv._speak_answers())
    conv.speech_started(b"")
    chunk = bytes(3200)  # 0.1 s of 16 kHz PCM16
    for i in range(700):
        conv.audio(chunk)
        await asyncio.sleep(0)
        if i == 620:  # second 62, after the cap cut the first turn
            conv.response_speak("Answer.")
            await asyncio.sleep(0)
            assert spoken == []
    conv.speech_ended()
    await _until(lambda: len(_delegations(rec.events)) == 2)
    assert _delegations(rec.events) == ["First part.", "Continuation."]
    await _until(lambda: spoken)
    assert spoken == ["Answer."]
    await conv.close()


async def test_speech_capped_after_a_pause_is_transcribed_whole():
    conv, rec = _conversation()
    heard: list[int] = []

    async def transcribe(pcm16: bytes) -> str:
        heard.append(len(pcm16))
        return "Long request."

    conv.llama = SimpleNamespace(transcribe=transcribe)
    conv.utterance = bytearray(MAX_TURN_BYTES - 2)
    conv.speech_paused()
    conv.audio(bytes(4))
    await _settle(conv)

    assert heard == [MAX_TURN_BYTES]
    assert _delegations(rec.events) == ["Long request."]


async def test_close_joins_a_speculative_pass_cut_at_the_cap_without_waiting_for_the_final_one():
    conv, rec = _conversation()
    gate = asyncio.Event()

    async def transcribe(pcm16: bytes) -> str:
        if len(pcm16) < MAX_TURN_BYTES:  # the speculative pass over the pause
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await gate.wait()
                raise
        return "Long request."

    conv.llama = SimpleNamespace(transcribe=transcribe)
    conv.utterance = bytearray(MAX_TURN_BYTES - 2)
    conv.speech_paused()
    speculative = conv.early
    await asyncio.sleep(0)
    conv.audio(bytes(4))
    await _until(lambda: _delegations(rec.events))

    closing = asyncio.create_task(conv.close())
    await asyncio.sleep(0.01)
    assert not closing.done()
    gate.set()
    await asyncio.wait_for(closing, 1)

    assert speculative.done()
    assert _delegations(rec.events) == ["Long request."]


async def test_a_message_over_the_size_cap_is_rejected_with_an_error():
    conv, rec = _conversation()
    conv.response_speak("x" * (MAX_MESSAGE_BYTES + 1))
    await _settle(conv)

    assert [e["type"] for e in rec.events] == ["error"]
    assert not conv.answers


async def test_pending_context_over_its_budget_is_rejected_and_the_rest_is_kept():
    conv, rec = _conversation()
    part = "x" * MAX_MESSAGE_BYTES
    for _ in range(MAX_TURN_TEXT_BYTES // MAX_MESSAGE_BYTES + 1):
        conv.session_context(None, part)
    await _settle(conv)
    conv._flush("session")

    assert [e["type"] for e in rec.events] == ["error"]
    assert len(conv.answers.popleft().text) == MAX_TURN_TEXT_BYTES


async def test_an_over_budget_answer_reports_one_error_and_keeps_its_accepted_prefix():
    conv, rec = _conversation()
    chunks = [f"{i:05d}".ljust(500, "x") for i in range(400)]  # a 200 KB answer, in omp's 500-byte chunks
    for chunk in chunks:
        conv.session_context(None, chunk)
    await _settle(conv)

    assert [e["type"] for e in rec.events] == ["error"]
    conv._flush("session")
    assert conv.answers.popleft().text == "".join(chunks[: MAX_TURN_TEXT_BYTES // 500])
    conv.session_context(None, chunks[0])
    conv._flush("session")
    assert len(conv.answers) == 1


async def test_pending_context_budget_is_shared_across_ids_and_released_on_flush():
    conv, rec = _conversation()
    part = "x" * MAX_MESSAGE_BYTES
    ids = [f"item{i}" for i in range(MAX_TURN_TEXT_BYTES // MAX_MESSAGE_BYTES + 1)]
    for item_id in ids:
        conv.delegation_context(None, part, item_id)
    await _settle(conv)

    assert [e["type"] for e in rec.events] == ["error"]
    for item_id in ids:
        conv._flush(item_id)
    conv.answers.clear()
    rec.events.clear()
    conv.delegation_context(None, part, "next")
    conv._flush("next")

    assert rec.events == []
    assert len(conv.answers) == 1


async def test_empty_context_chunks_are_not_held():
    conv, rec = _conversation()
    for _ in range(100):
        conv.session_context(None, "")
    await _settle(conv)

    assert conv.pending == {}
    assert conv.timers == {}


async def test_answers_over_the_queue_cap_are_rejected_and_the_queued_ones_kept():
    conv, rec = _conversation()
    for _ in range(MAX_QUEUED_ANSWERS + 1):
        conv.response_speak("Hello there.")
    await _settle(conv)

    assert len(conv.answers) == MAX_QUEUED_ANSWERS
    assert [e["type"] for e in rec.events] == ["error"]


async def test_barge_in_before_any_audio_reports_one_interruption_with_empty_heard_text():
    conv, rec = _conversation()
    conv.speaker = asyncio.create_task(asyncio.sleep(3600))
    conv.interrupt()
    conv.interrupt()
    await _settle(conv)

    assert rec.events == [{"type": "turn.interrupted", "heard_text": ""}]


async def test_repeated_barge_in_reports_the_heard_text_once():
    conv, rec = _conversation()
    conv.speaker = asyncio.create_task(asyncio.sleep(3600))
    conv.heard = ["Hello there."]
    conv.interrupt()
    conv.interrupt()
    await _settle(conv)

    assert rec.events == [{"type": "turn.interrupted", "heard_text": "Hello there."}]


async def test_barge_in_drops_waiting_answers_but_keeps_background_updates():
    conv, rec = _conversation()
    spoken: list[str] = []

    async def speak(text: str, lang: str, voice: str | None):
        spoken.append(text)
        if text == "First answer.":
            await asyncio.sleep(3600)
        yield b"\x01\x00"

    conv.tts = SimpleNamespace(speak=speak)
    conv._spawn(conv._speak_answers())
    conv.response_speak("First answer.")
    await _until(lambda: spoken)
    conv.response_speak("Second answer.")
    conv.session_context(None, "Background news.")
    conv._flush("session")
    conv.interrupt()
    await _until(lambda: any(e["type"] == "turn.done" for e in rec.events))
    await asyncio.sleep(0.01)
    await conv.close()

    assert spoken == ["First answer.", "Background news."]


async def test_barge_in_drops_the_rest_of_an_answer_still_arriving_in_chunks():
    conv, _ = _conversation()
    conv.speaker = asyncio.create_task(asyncio.sleep(3600))
    conv.delegation_context(None, "The old answer ", "old")
    conv.interrupt()
    conv.delegation_context(None, "goes on.", "old")
    conv._flush("old")
    conv.delegation_context(None, "The new answer.", "new")
    conv._flush("new")

    assert [waiting.text for waiting in conv.answers] == ["The new answer."]
    assert conv.pending_bytes == 0


async def test_barge_in_closes_the_synthesis_stream_with_the_reply():
    conv, _ = _conversation()
    conv.out = OutboundTrack()
    await conv.out.push(bytes(OUT_QUEUE_BYTES))
    closed = []

    async def speak(text: str, lang: str, voice: str | None):
        try:
            while True:
                yield bytes(4)
        finally:
            closed.append(True)

    conv.tts = SimpleNamespace(speak=speak)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await asyncio.sleep(0.01)  # the reply is now waiting for room in the full track
    speaker = conv.speaker
    conv.interrupt()
    async with asyncio.timeout(1):
        await asyncio.wait({speaker})

    assert closed == [True]
    await conv.close()


async def test_an_answer_waits_until_every_ended_turn_is_transcribed():
    conv, rec = _conversation()
    spoken: list[str] = []

    async def speak(text: str, lang: str, voice: str | None):
        spoken.append(text)
        yield b"\x01\x00"

    conv.tts = SimpleNamespace(speak=speak)
    first, first_transcript = _pending_turn(conv)
    second, second_transcript = _pending_turn(conv)
    turns = [asyncio.create_task(conv._user_turn(turn)) for turn in (first, second)]
    conv._spawn(conv._speak_answers())
    conv.response_speak("Earlier answer.")
    first_transcript.set_result("First request.")
    await asyncio.sleep(0.01)
    assert spoken == []

    second_transcript.set_result("Use Python.")  # short enough to pass for a backchannel over a playing answer
    await asyncio.gather(*turns)
    await _until(lambda: spoken)
    await conv.close()

    assert _delegations(rec.events) == ["First request.", "Use Python."]
    assert spoken == ["Earlier answer."]


async def test_playback_backpressure_is_not_a_synthesis_timeout(monkeypatch):
    monkeypatch.setattr(conversation_module, "TTS_TIMEOUT_S", 0.05)
    conv, rec = _conversation()

    async def speak(text: str, lang: str, voice: str | None):
        for _ in range(3):
            yield b"\x01\x00"

    async def slow_push(pcm16: bytes, on_start=None) -> None:
        await asyncio.sleep(0.03)

    conv.tts = SimpleNamespace(speak=speak)
    conv.out.push = slow_push
    await conv._speak("Hello there.", [])

    assert rec.events[-1]["type"] == "turn.done"


async def test_barge_in_once_the_next_reply_is_published_reports_only_that_reply():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_speaks_only_old)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Old audible answer.")
    conv.response_speak("New silent answer.")
    await _until(lambda: conv.speaker is not None)
    old = conv.speaker
    await _until(lambda: conv.speaker is not None and conv.speaker is not old)
    conv.interrupt()
    await _until(lambda: any(e["type"] == "turn.interrupted" for e in rec.events))
    await conv.close()

    assert [e for e in rec.events if e["type"] == "turn.interrupted"] == [{"type": "turn.interrupted", "heard_text": ""}]


async def test_barge_in_while_turn_done_is_being_sent_reports_no_interruption():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_speaks_only_old)
    delivering = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def emit(event: dict) -> None:
        rec.events.append(event)
        if event["type"] == "turn.done":
            delivering.set()
            await release.wait()
            finished.set()

    conv.emit = emit
    conv._spawn(conv._speak_answers())
    conv.response_speak("Old audible answer.")
    await _until(delivering.is_set)
    conv.interrupt()
    release.set()
    async with asyncio.timeout(1):
        await finished.wait()
    await conv.close()

    assert [e["type"] for e in rec.events if e["type"].startswith("turn.")] == ["turn.done"]


async def test_close_joins_a_reply_stalled_sending_its_completion():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_speaks_only_old)
    speaker = None

    async def emit(event: dict) -> None:
        nonlocal speaker
        rec.events.append(event)
        if event["type"] == "turn.done":
            speaker = asyncio.current_task()
            await asyncio.Event().wait()

    conv.emit = emit
    conv._spawn(conv._speak_answers())
    conv.response_speak("Old audible answer.")
    await _until(lambda: speaker is not None)
    await asyncio.wait_for(conv.close(), 1)

    assert speaker.cancelled()


async def test_a_reply_cut_off_by_a_stopped_track_is_not_reported_done():
    conv, rec = _conversation()
    track = OutboundTrack()
    conv.out = track
    await track.push(bytes(OUT_QUEUE_BYTES))

    async def speak(text: str, lang: str, voice: str | None):
        yield bytes(4)

    conv.tts = SimpleNamespace(speak=speak)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await asyncio.sleep(0.01)  # the reply is now waiting for room in the full track
    speaker = conv.speaker
    track.stop()
    async with asyncio.timeout(1):
        await asyncio.wait({speaker})
    await conv.close()

    assert rec.events == []


async def test_close_returns_at_its_join_bound_when_a_reply_ignores_cancellation(monkeypatch):
    monkeypatch.setattr(conversation_module, "CLOSE_JOIN_TIMEOUT_S", 0.02)
    conv, rec = _conversation()
    started = asyncio.Event()
    release = asyncio.Event()
    closed = []

    async def stubborn_speak(text: str, lang: str, voice: str | None):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await release.wait()  # cleanup that outlives the cancel
        yield b""

    async def http_close() -> None:
        closed.append(True)

    conv.http = SimpleNamespace(close=http_close)
    conv.tts = SimpleNamespace(speak=stubborn_speak)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await started.wait()
    async with asyncio.timeout(1):
        await conv.close()

    assert closed == [True]
    release.set()


async def test_a_reply_that_ignores_its_cancel_is_not_also_reported_done():
    conv, rec = _conversation()
    started = asyncio.Event()

    async def swallowing_speak(text: str, lang: str, voice: str | None):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
        yield bytes(4)

    conv.tts = SimpleNamespace(speak=swallowing_speak)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await started.wait()
    speaker = conv.speaker
    conv.interrupt()
    async with asyncio.timeout(1):
        await asyncio.wait({speaker})
    await _until(lambda: rec.events)

    assert [e["type"] for e in rec.events if e["type"].startswith("turn.")] == ["turn.interrupted"]


async def test_a_trickling_synthesis_is_cut_at_one_deadline_for_the_whole_request(monkeypatch):
    monkeypatch.setattr(conversation_module, "TTS_TIMEOUT_S", 0.04)
    conv, rec = _conversation()

    async def trickle(text: str, lang: str, voice: str | None):
        for _ in range(8):
            await asyncio.sleep(0.015)
            yield b"\x01\x00"

    conv.tts = SimpleNamespace(speak=trickle)
    with pytest.raises(TimeoutError):
        await conv._speak("Hello there.", [])


async def test_close_retrieves_a_reply_that_already_failed():
    conv, rec = _conversation()
    errors: list[dict] = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: errors.append(context))

    async def fail() -> None:
        raise RuntimeError("tts down")

    conv.speaker = asyncio.create_task(fail())
    await asyncio.sleep(0)
    await conv.close()
    conv.speaker = None
    gc.collect()

    assert errors == []


async def test_barge_in_during_a_stalled_reply_is_not_a_failure():
    conv, rec = _conversation()
    conv.tts = SimpleNamespace(speak=_tts_stalls)
    conv._spawn(conv._speak_answers())
    conv.response_speak("Hello there.")
    await _until(lambda: conv.speaker is not None)
    speaker = conv.speaker
    conv.interrupt()
    await asyncio.wait({speaker})
    for _ in range(5):  # lets the answer worker observe the cancelled speaker
        await asyncio.sleep(0)
    await conv.close()

    assert not any(e["type"] == "error" for e in rec.events)
    assert rec.closed == []
