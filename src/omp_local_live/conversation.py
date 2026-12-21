"""The voice model as omp's ears and mouth: every utterance is transcribed and handed to omp's agent as a
delegation; the agent's answers that omp sends back are spoken. The model itself never answers or calls tools."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import NamedTuple

import aiohttp

from .audio import VAD_RATE, OutboundTrack, SpeechTempo, TrackStopped
from .commands import CommandSpeech
from .config import LFM_VOICES, Config
from .llama import LlamaHttp
from .text import (
    SentenceSplitter,
    SpokenUnits,
    agent_text,
    detect_language,
    join_shown,
    speakable,
    speech_chunks,
    speech_plan,
)
from .tts import TtsBackend, make_tts

log = logging.getLogger(__name__)
# omp splits long context into 500-byte chunks sent back to back; they are spoken once no more arrive.
CONTEXT_DEBOUNCE_SECONDS = 0.4
# Short words while an answer plays ("mm-hm", "okay") that did not interrupt it are not requests.
BACKCHANNEL_MAX_WORDS = 2
# Deadlines on backend calls: a transcription, or the synthesis of one sentence, that keeps the call waiting longer in
# total fails its turn or reply.
ASR_TIMEOUT_S = 30
TTS_TIMEOUT_S = 60
CLOSE_JOIN_TIMEOUT_S = 2  # a task that ignores its cancel is abandoned so Call.close can finish teardown
# Consecutive backend failures before the call is closed, so omp is not left waiting without an outcome.
BACKEND_FAILURES_TO_CLOSE = 3
# Bounds on what one client can make the bridge hold. Speech past the cap is cut and still answered; text over
# budget is rejected with an error event and the call continues.
MAX_TURN_SECONDS = 60
MAX_TURN_BYTES = MAX_TURN_SECONDS * VAD_RATE * 2
MAX_TURN_TEXT_BYTES = 32768
MAX_MESSAGE_BYTES = 4096
MAX_QUEUED_ANSWERS = 8
SESSION_KEY = "session"  # the pending key of background updates; answers use their delegation's id


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


@dataclass
class Turn:
    """One user utterance, from its end until it is delegated or dropped."""

    ended_at: float
    transcript: asyncio.Task
    settled: bool = False
    spoken: str = ""  # raw transcript
    text: str = ""  # the delegation; empty when dropped


class Waiting(NamedTuple):
    """Text waiting to be spoken."""

    text: str
    update: bool  # background news rather than an answer: omp sends it once, for the next pause, so a barge-in keeps it


@dataclass(frozen=True)
class Rebuilt:
    """What `Conversation.prepare` built for a new config, ready for `apply`."""

    cfg: Config
    units: SpokenUnits
    commands: CommandSpeech
    lang: str


class Conversation:
    def __init__(
        self,
        cfg: Config,
        base_url: str,
        api_key: str,
        out: OutboundTrack,
        emit: Callable[[dict], Awaitable[None]],
        close_call: Callable[[str], None],
        tts: TtsBackend | None = None,
    ):
        self.cfg = cfg
        self.base_url = base_url
        self.api_key = api_key
        self.out = out
        self.emit = emit
        self.close_call = close_call
        self.failures = 0  # backend calls failed in a row
        self.close_requested = False  # the failure-triggered close is asked for once per call
        self.http: aiohttp.ClientSession | None = None
        self.llama: LlamaHttp | None = None
        self.tts = tts  # built from the default profile on start() when not given

        self.session_id = _new_id("sess")
        self.instructions = ""
        self.voice: str | None = None  # omp's LFM3 voice; None uses the profile's
        self.lang = cfg.conversation.fallback_language
        self.units = SpokenUnits(cfg.conversation.units)
        self.commands = CommandSpeech(cfg.conversation.commands)

        self.started = False
        self.utterance: bytearray | None = None  # 16 kHz PCM16 of the open user turn
        self.early: asyncio.Task | None = None  # transcription started at the first pause of the utterance
        self.turns: deque[Turn] = deque()  # user turns not yet delegated, in the order they ended
        self.delivery = asyncio.Lock()  # delegations go out in turn order
        self.answer_due_from: float | None = None  # end of the latest delegated turn, until its answer starts
        self.speaker: asyncio.Task | None = None  # the answer being spoken
        self.heard: list[str] = []  # sentences of that answer that started playing
        self.answers: deque[Waiting] = deque()
        self.recheck = asyncio.Event()  # set when an answer is queued or a turn settles: the next one may be due
        self.pending: dict[str, list[str]] = {}
        self.pending_bytes = 0  # across all keys: the budget bounds what is held, however many ids are open
        self.refused: set[str] = set()  # keys whose further chunks are dropped until their flush, so no gap is spoken
        self.timers: dict[str, asyncio.TimerHandle] = {}
        self.tasks: set[asyncio.Task] = set()

    # ---- lifecycle

    def prepare(self, cfg: Config) -> Rebuilt:
        """Builds what changed in cfg without touching this conversation; a failed build raises and changes nothing.
        `apply` swaps the result in. Read per use from self.cfg: barge-in, replacements and speed."""
        old = self.cfg.conversation
        units = SpokenUnits(cfg.conversation.units) if cfg.conversation.units != old.units else self.units
        commands = CommandSpeech(cfg.conversation.commands) if cfg.conversation.commands != old.commands else self.commands
        lang = cfg.conversation.fallback_language if cfg.conversation.fallback_language != old.fallback_language else self.lang
        return Rebuilt(cfg, units, commands, lang)

    def apply(self, rebuilt: Rebuilt) -> None:
        self.cfg, self.units, self.commands, self.lang = rebuilt.cfg, rebuilt.units, rebuilt.commands, rebuilt.lang

    async def start(self, session: dict) -> None:
        self.update(session)
        self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5))
        self.llama = LlamaHttp(self.http, self.base_url, self.api_key)
        if self.tts is None:
            self.tts = make_tts(self.cfg, self.llama)
        self._spawn(self._speak_answers())
        self.started = True

    def update(self, session: dict) -> None:
        if isinstance(session.get("instructions"), str):
            self.instructions = session["instructions"]
        voice = ((session.get("audio") or {}).get("output") or {}).get("voice")
        if isinstance(voice, str) and voice.lower() in LFM_VOICES:
            self.voice = voice.lower()

    async def close(self) -> None:
        for timer in self.timers.values():
            timer.cancel()
        children = [task for task in (self.speaker, self.early, *self.tasks) if task]
        for task in children:
            if not task.cancelling():  # a second cancel would cut short a cleanup already under way
                task.cancel()
        if children:
            _, stuck = await asyncio.wait(children, timeout=CLOSE_JOIN_TIMEOUT_S)
            for task in stuck:
                log.warning("task ignored cancellation at close: %s", task.get_coro())
        if self.http:
            await self.http.close()

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("conversation task failed", exc_info=task.exception())

    # ---- the user's speech, from the turn detector

    @property
    def speaking(self) -> bool:
        return (self.speaker is not None and not self.speaker.done()) or self.out.busy

    @property
    def user_quiet(self) -> bool:
        """Nothing the user said is still open or being transcribed, so an answer may start."""
        return self.utterance is None and all(turn.settled for turn in self.turns)

    def speech_started(self, preroll: bytes) -> None:
        if not self.started:
            return
        self.utterance = bytearray(preroll)

    def audio(self, pcm16: bytes) -> None:
        view = memoryview(pcm16)
        offset = 0
        while self.utterance is not None and offset < len(view):
            take = min(MAX_TURN_BYTES - len(self.utterance), len(view) - offset)
            self.utterance += view[offset : offset + take]
            offset += take
            if len(self.utterance) >= MAX_TURN_BYTES:
                self.speech_ended(cut=True)  # the turn is transcribed as it stands; the speech goes on in the next one

    def speech_progress(self, speech_ms: int) -> None:
        if self.utterance is not None and self.speaking and speech_ms >= self.cfg.vad.barge_in_ms:
            self.interrupt()

    def speech_paused(self) -> None:
        if self.utterance is not None:
            self.early = self._spawn(self._transcribe(bytes(self.utterance)))

    def speech_resumed(self) -> None:
        if self.early is not None:
            self.early.cancel()
            self.early = None

    def speech_ended(self, cut: bool = False) -> None:
        if self.utterance is None:
            return
        early = self.early
        self.early = None
        if cut and early is not None:  # the speculative pass saw a shorter utterance than the one transcribed
            early.cancel()
            early = None
        transcript = self._spawn(self._final_transcript(early, self.utterance))
        turn = Turn(ended_at=time.monotonic(), transcript=transcript)
        self.utterance = bytearray() if cut else None
        self.turns.append(turn)
        self._spawn(self._user_turn(turn))

    async def _transcribe(self, pcm16: bytes) -> str | None:
        """The transcript, or None when the backend failed or stalled."""
        try:
            return await asyncio.wait_for(self.llama.transcribe(pcm16), ASR_TIMEOUT_S)
        except Exception:
            log.exception("transcription failed")
            return None

    async def _final_transcript(self, early: asyncio.Task | None, pcm16: bytearray) -> str | None:
        """The speculative transcript when it succeeded, else a fresh attempt at the whole utterance."""
        if early is not None:
            spoken = await early
            if spoken is not None:
                return spoken
        return await self._transcribe(bytes(pcm16))

    async def _backend_failed(self, what: str) -> None:
        self.failures += 1
        if self.failures >= BACKEND_FAILURES_TO_CLOSE and not self.close_requested:
            self.close_requested = True  # requested before the event goes out, which sideband backpressure can hold
            self.close_call(f"{BACKEND_FAILURES_TO_CLOSE} backend failures in a row")
        await self.emit({"type": "error", "error": {"type": "server_error", "message": f"{what} failed"}})

    async def _user_turn(self, turn: Turn) -> None:
        spoken = await turn.transcript
        if spoken is None:
            await self._backend_failed("transcription")
        else:
            self.failures = 0
            turn.spoken = spoken
            text = self.cfg.replacements.apply(spoken)
            log.info("user turn: %d chars (%.0f ms after speech end)", len(text), (time.monotonic() - turn.ended_at) * 1000)
            log.debug("user: %r", text)
            if spoken and self.speaking and len(spoken.split()) <= BACKCHANNEL_MAX_WORDS:
                log.debug("backchannel ignored: %r", spoken)
            elif spoken:
                turn.text = text
        turn.settled = True
        self.recheck.set()
        async with self.delivery:
            while self.turns and self.turns[0].settled:
                head = self.turns.popleft()
                if head.text:
                    await self._delegate(head)

    async def _delegate(self, turn: Turn) -> None:
        self.interrupt()
        self.lang = detect_language(turn.spoken, self.lang)
        self.answer_due_from = turn.ended_at
        await self.emit({"type": "input_transcript.added", "item": {"text": turn.text}})
        await self.emit({"type": "turn.done", "turn": {"role": "user", "transcript": turn.text}})
        item_id = _new_id("deleg")
        await self.emit({"type": "delegation.created", "item": {"type": "delegation", "target": "client", "id": item_id, "content": [{"type": "input_text", "text": turn.text}]}})
        log.info("delegation %s: %d chars", item_id, len(turn.text))
        log.debug("delegation %s: %r", item_id, turn.text)

    # ---- the agent's answers, from omp

    def response_speak(self, text: str) -> None:
        if len(text.encode()) > MAX_MESSAGE_BYTES:
            self._reject(f"response text exceeds {MAX_MESSAGE_BYTES} bytes")
            return
        self._queue_answer(text)

    def delegation_context(self, channel: str | None, text: str, item_id: str) -> None:
        if channel == "commentary":
            log.debug("commentary for %s not spoken: %r", item_id, text)
            return
        self._collect(item_id or "delegation", text)

    def session_context(self, channel: str | None, text: str) -> None:
        if channel == "commentary":
            log.debug("session commentary not spoken: %r", text)
            return
        self._collect(SESSION_KEY, text)

    def state_update(self, state: str) -> None:
        log.debug("agent state not spoken: %r", state)

    def _collect(self, key: str, text: str) -> None:
        if not text:
            return
        if key in self.refused:  # the rest of the key is dropped; its chunks still keep it open
            self._debounce(key)
            return
        size = len(text.encode())
        if size > MAX_MESSAGE_BYTES:
            self._overflow(key, f"context text exceeds {MAX_MESSAGE_BYTES} bytes")
            return
        if self.pending_bytes + size > MAX_TURN_TEXT_BYTES:
            self._overflow(key, f"pending context exceeds {MAX_TURN_TEXT_BYTES} bytes")
            return
        self.pending.setdefault(key, []).append(text)
        self.pending_bytes += size
        self._debounce(key)

    def _overflow(self, key: str, reason: str) -> None:
        """Reports the first refused chunk of a key and drops the rest of it until the key flushes."""
        self.refused.add(key)
        self._debounce(key)  # the mark clears on flush even when none of this key's text is pending
        self._reject(reason)

    def _debounce(self, key: str) -> None:
        if key in self.timers:
            self.timers[key].cancel()
        self.timers[key] = asyncio.get_running_loop().call_later(CONTEXT_DEBOUNCE_SECONDS, self._flush, key)

    def _flush(self, key: str) -> None:
        self.timers.pop(key, None)
        self.refused.discard(key)
        text = self._take_pending(key)
        if text:
            self._queue_answer(text, update=key == SESSION_KEY)

    def _take_pending(self, key: str) -> str:
        text = "".join(self.pending.pop(key, []))
        self.pending_bytes -= len(text.encode())
        return text

    def _queue_answer(self, text: str, update: bool = False) -> None:
        if len(self.answers) >= MAX_QUEUED_ANSWERS:
            self._reject(f"more than {MAX_QUEUED_ANSWERS} answers waiting")
            return
        self.answers.append(Waiting(text, update))
        self.recheck.set()

    def _reject(self, reason: str) -> None:
        log.warning("rejected: %s", reason)
        self._spawn(self.emit({"type": "error", "error": {"type": "invalid_request_error", "message": reason}}))

    async def _speak_answers(self) -> None:
        """Speaks answers one after another, each once the user is not talking."""
        while True:
            # Taken only once it can start: until then a barge-in can still drop it.
            while not (self.answers and self.user_quiet):
                self.recheck.clear()
                await self.recheck.wait()
            text = self.answers.popleft().text
            heard: list[str] = []  # this reply's sentences; published with it, so a barge-in never sees the last reply's
            self.heard = heard
            speaker = self.speaker = self._spawn(self._speak(text, heard))
            await asyncio.wait({speaker})
            if speaker.cancelled():  # barge-in
                continue
            if speaker.exception() is not None:
                self.out.clear()
                await self._backend_failed("speech synthesis")

    async def _speak(self, text: str, heard: list[str]) -> None:
        reply = asyncio.current_task()
        self.speaker = reply  # a barge-in clears this; the check before turn.done sees it
        commands = self.commands if self.commands.enabled else None
        splitter = SentenceSplitter(self.units, protect=commands.spans if commands else None)
        pieces = splitter.feed(agent_text(text)) + splitter.flush()
        lang = detect_language(" ".join(speakable(piece, self.units) for piece in pieces), self.lang)
        if commands:
            chunks = speech_chunks(
                pieces,
                splitter.seams,
                lang,
                self.units,
                protect=lambda piece: commands.spans(piece, final=True),
                measure=lambda piece: commands.measure(piece, lang, self.units),
            )
            utterances = commands.render(chunks, self.units, lang)
        else:
            utterances = speech_plan(pieces, splitter.seams, lang, self.units)
        if not utterances:
            return
        log.info("speaking %d sentences (%s)", len(utterances), lang)
        speed = self.cfg.conversation.speed
        try:
            for utt in utterances:
                started: Callable[[], None] | None = self._on_sentence_start(utt.shown, heard, utt.seam)
                tempo = SpeechTempo(speed) if speed != 1.0 else None
                waited = 0.0  # time spent waiting on the backend for this request; playback backpressure does not count
                # Closed here, not by the garbage collector: a barge-in mostly lands in `push`, and the model goes on
                # synthesizing the abandoned sentence until its stream closes.
                async with aclosing(self.tts.speak(utt.speech, utt.lang, self.voice)) as chunks:
                    while True:
                        began = time.monotonic()
                        try:
                            pcm = await asyncio.wait_for(anext(chunks), TTS_TIMEOUT_S - waited)
                        except StopAsyncIteration:
                            break
                        finally:
                            waited += time.monotonic() - began
                        if self.speaker is not reply:  # barge-in landed while the backend ignored its cancel
                            return
                        if tempo:
                            pcm = tempo.feed(pcm)
                        if pcm:
                            await self.out.push(pcm, started)
                            started = None
                self.failures = 0  # this sentence's synthesis call succeeded; a reply with nothing to say makes no call
                if tempo:
                    await self.out.push(tempo.flush(), started)
            await self.out.drained.wait()
        except TrackStopped:  # the call ended mid-reply; its audio was dropped, so nothing was spoken to report
            return
        if self.out.readyState != "live":  # stopped after the last push: drained without playing
            return
        if self.speaker is not reply:
            return
        self.speaker = None  # complete: a barge-in from here on has nothing to interrupt
        await self.emit({"type": "turn.done", "turn": {"role": "assistant", "transcript": join_shown(utterances)}})

    def _on_sentence_start(self, sentence: str, heard: list[str], seam: bool) -> Callable[[], None]:
        def started() -> None:
            if self.answer_due_from is not None:
                log.info("voice-to-voice %.0f ms (from VAD end of speech)", (time.monotonic() - self.answer_due_from) * 1000)
                self.answer_due_from = None
            if seam and heard:
                heard[-1] += sentence
            else:
                heard.append(sentence)
            self._spawn(self.emit({"type": "output_transcript.added", "item": {"text": " ".join(heard)}}))
        return started

    def _drop_waiting_answers(self) -> int:
        """Drops answers queued or still arriving in chunks, and returns how many; background updates stay."""
        updates = [waiting for waiting in self.answers if waiting.update]
        arriving = self.pending.keys() - {SESSION_KEY}
        dropped = len(self.answers) - len(updates) + len(arriving)
        self.answers = deque(updates)
        for key in arriving:
            self._take_pending(key)
            self.refused.add(key)
        return dropped

    def interrupt(self) -> None:
        """Barge-in: stops the answer being spoken, drops the answers waiting behind it and tells omp what was heard."""
        self.out.clear()
        speaker = self.speaker
        if speaker is None or speaker.done():
            return
        self.speaker = None  # one interruption per reply, however often barge-in fires before it ends
        speaker.cancel()
        dropped = self._drop_waiting_answers()
        heard = " ".join(self.heard).strip()
        log.info("barge-in after %d chars, %d waiting answers dropped", len(heard), dropped)
        log.debug("barge-in after %r", heard)
        self._spawn(self.emit({"type": "turn.interrupted", "heard_text": heard}))
