"""End to end: an aiortc client plays omp (and omp's agent) against a running bridge, with the real model and
`say` speech. The bridge transcribes each utterance into `delegation.created`; the agent answers omp sends back
are spoken."""

from __future__ import annotations

import asyncio
import io
import re
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path

import aiohttp
import pytest

from conftest import AUDIO_OFFER, LLAMA_KEY, Bridge, MemorySampler, llama_pids, llama_url, record, wait_no_llama
from omp_client import OmpClient
from omp_local_live.text import detect_language

HERE = Path(__file__).parent
pytestmark = pytest.mark.live

SPEECH = {
    "de": ("Bitte lies die Datei README und fass sie zusammen.", "Anna", ("readme", "zusammen")),
    "en": ("Please run the tests and tell me which ones fail.", "Samantha", ("tests", "fail")),
}
ANSWERS = {
    "de": "Ich habe die README gelesen. Sie beschreibt eine lokale Sprachbrücke für den Live-Modus von omp.",
    "en": "I ran the tests. Two of them fail, both in the config loader.",
}


def is_assistant_done(e: dict) -> bool:
    return e["turn"]["role"] == "assistant"


def audible_frames_between(client: OmpClient, start: float, end: float) -> int:
    return sum(start < t <= end for t in client.audible)


async def transcribe(url: str, pcm16: bytes) -> str:
    """Runs received speech back through the call's own model, to check what was said."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm16)
    form = aiohttp.FormData()
    form.add_field("file", buf.getvalue(), filename="a.wav", content_type="audio/wav")
    form.add_field("model", "asr")
    headers = {"Authorization": f"Bearer {LLAMA_KEY}"}
    async with aiohttp.ClientSession() as http, http.post(f"{url}/v1/audio/transcriptions", data=form, headers=headers) as r:
        return (await r.json())["text"]


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


async def spoken_turn(client: OmpClient, bridge: Bridge, lang: str) -> dict:
    """User speaks, omp gets a delegation, the agent's answer comes back and is spoken; asserts omp's contract."""
    text, voice, keywords = SPEECH[lang]
    t0 = time.monotonic()
    speech_end = await client.say(text, voice)
    t_user, user_done = await client.wait_for("turn.done", since=t0, pred=lambda e: e["turn"]["role"] == "user", timeout=30)
    heard = user_done["turn"]["transcript"]
    inputs = client.of("input_transcript.added", since=t0)
    assert inputs and inputs[-1]["item"]["text"] == heard
    for word in keywords:
        assert word in heard.lower(), f"transcript {heard!r} lacks {word!r}"
    t_deleg, created = await client.wait_for("delegation.created", since=t0, timeout=10)
    item = created["item"]
    assert item["type"] == "delegation" and item["target"] == "client" and item["id"]
    assert [c["text"] for c in item["content"] if c["type"] == "input_text"] == [heard]

    # omp's agent answers; omp sends short answers as response.speak
    answer = ANSWERS[lang]
    await client.send({"type": "response.speak", "text": answer, "delegation_item_id": item["id"]})
    t_done, done = await client.wait_for("turn.done", since=t_deleg, pred=is_assistant_done, timeout=60)
    assert done["turn"]["transcript"] == answer
    outputs = client.of("output_transcript.added", since=t_deleg)
    assert outputs and outputs[-1]["item"]["text"] == answer
    frames = audible_frames_between(client, t_deleg, t_done + 0.5)
    assert frames >= 50, f"only {frames} audible frames (20 ms each)"
    first_audio = client.first_audio_after(t_deleg)

    back = await transcribe(llama_url(), client.audio_between(t_deleg, t_done + 0.5))
    overlap = len(words(back) & words(answer)) / len(words(answer))
    assert detect_language(back, "?") == lang, back
    assert overlap >= 0.7, f"spoken {back!r} vs {answer!r}"
    return {
        "transcript": heard,
        "speech_end_to_delegation_s": round(t_deleg - speech_end, 3),
        "answer_to_first_audio_s": round(first_audio - t_deleg, 3),
        "speech_end_to_first_audio_s": round(first_audio - speech_end, 3),
        "spoken_back": back,
        "audible_s": round(frames * 0.02, 2),
    }


def load_seconds(bridge: Bridge) -> list[float]:
    return [float(x) for x in re.findall(r"llama-server ready in ([\d.]+) s", bridge.log_path.read_text())]


@pytest.mark.parametrize("lang", ["de", "en"])
async def test_conversation(bridge: Bridge, lang: str):
    assert not llama_pids()
    async with OmpClient(bridge.base) as client, MemorySampler(bridge.proc.pid) as mem:
        await client.connect()
        await client.wait_for("session.started", timeout=30)
        assert len(llama_pids()) == 1
        result = await spoken_turn(client, bridge, lang)
        mem.footprints()
    assert wait_no_llama(3) is not None
    record(f"conversation_{lang}", {**result, "post_s": round(client.post_seconds, 2), "load_s": load_seconds(bridge)[-1],
                                    "peak_rss_llama_mb": round(mem.peak_llama), "peak_rss_bridge_mb": round(mem.peak_bridge),
                                    "footprint_llama_mb": mem.footprint_llama, "footprint_bridge_mb": mem.footprint_bridge})


async def test_agent_messages(bridge: Bridge):
    """omp's other ways to deliver agent output: chunked final answers, updates, and silent commentary."""
    async with OmpClient(bridge.base) as client:
        await client.connect()
        await client.wait_for("session.started", timeout=30)
        t0 = time.monotonic()
        await client.say(SPEECH["de"][0], "Anna")
        _, created = await client.wait_for("delegation.created", since=t0, timeout=30)
        item_id = created["item"]["id"]

        # a long answer or one with code comes as delegation.context.append, in chunks of at most 500 bytes
        final = ('"Agent Final Message":\n\nDie README beschreibt die Brücke. Beispiel:\n```toml\nport = 8765\n```\n'
                 "Das Modell wird beim Anruf geladen und danach entladen.")
        t1 = time.monotonic()
        for chunk in (final[:40], final[40:]):
            await client.send({"type": "delegation.context.append", "delegation_item_id": item_id, "content": [{"type": "input_text", "text": chunk}]})
        _, done = await client.wait_for("turn.done", since=t1, pred=is_assistant_done, timeout=60)
        spoken = done["turn"]["transcript"]
        assert spoken == "Die README beschreibt die Brücke. Beispiel: Das Modell wird beim Anruf geladen und danach entladen."

        # background work reporting back
        update = ('"Agent Update":\n\nWork you started earlier reported back. Tell the user about it briefly at the next natural '
                  "pause in the conversation; do not interrupt them. If they are in the middle of something else, wait until "
                  "they finish.\n\nThe build is green again.")
        t2 = time.monotonic()
        await client.send({"type": "session.context.append", "channel": "speakable", "content": [{"type": "input_text", "text": update}]})
        _, done2 = await client.wait_for("turn.done", since=t2, pred=is_assistant_done, timeout=60)
        assert done2["turn"]["transcript"] == "The build is green again."

        # progress commentary and live state stay silent
        t3 = time.monotonic()
        await client.send({"type": "delegation.context.append", "delegation_item_id": item_id, "channel": "commentary", "content": [{"type": "input_text", "text": "Reading README.md"}]})
        await client.send({"type": "session.state.update", "state": "agent: running"})
        await asyncio.sleep(2.5)
        assert not client.of("output_transcript.added", since=t3)
        assert audible_frames_between(client, t3 + 0.3, time.monotonic()) == 0
    assert wait_no_llama(3) is not None
    record("agent_messages", {"final": spoken, "update": done2["turn"]["transcript"]})


async def test_barge_in(bridge: Bridge):
    async with OmpClient(bridge.base) as client:
        await client.connect()
        await client.wait_for("session.started", timeout=30)
        long_answer = " ".join(["Ich habe mir das ganze Projekt angesehen und erkläre dir jetzt jede Datei im Detail."] * 6)
        t0 = time.monotonic()
        await client.send({"type": "response.speak", "text": long_answer})
        await client.wait_for("output_transcript.added", since=t0, timeout=30)
        await asyncio.sleep(1.5)
        t1 = time.monotonic()
        await client.say("Stopp, warte mal kurz. Lies lieber die Datei main.py.", "Anna")
        t_int, interrupted = await client.wait_for("turn.interrupted", since=t0, timeout=10)
        assert interrupted["heard_text"] and interrupted["heard_text"] in long_answer
        assert not [e for e in client.of("turn.done", since=t0) if is_assistant_done(e)]
        _, created = await client.wait_for("delegation.created", since=t1, timeout=30)
        assert "main" in created["item"]["content"][0]["text"].lower()
        # nothing more of the interrupted answer plays
        await asyncio.sleep(1.0)
        assert audible_frames_between(client, t_int + 0.5, time.monotonic()) == 0
    assert wait_no_llama(3) is not None
    record("barge_in", {"heard_text": interrupted["heard_text"], "new_request": created["item"]["content"][0]["text"],
                        "speech_start_to_interrupt_s": round(t_int - t1, 2)})


async def test_lifecycle(bridge: Bridge):
    assert llama_pids() == [], "llama-server running before the call"
    async with OmpClient(bridge.base) as client:
        await client.connect()
        await client.wait_for("session.started", timeout=30)
        during = llama_pids()
        assert len(during) == 1, during
        assert bridge.health() == {"ok": True}

        # one call at a time
        async with aiohttp.ClientSession() as http:
            async with http.post(f"{bridge.base}/realtime/calls", data=AUDIO_OFFER, headers={"Content-Type": "application/sdp"}) as r:
                assert r.status == 409
                assert "already active" in (await r.json())["error"]["message"]

        t_close = time.monotonic()
        await client.close(graceful=True)
    assert wait_no_llama(3) is not None, f"llama-server still running 3 s after session.close: {llama_pids()}"
    record("unload_after_close_s", round(time.monotonic() - t_close, 2))

    # abrupt disconnect: the client process dies without session.close
    proc = subprocess.Popen([sys.executable, str(HERE / "abrupt_client.py"), bridge.base], stdout=subprocess.PIPE, text=True)
    try:
        start_line = await asyncio.wait_for(asyncio.to_thread(proc.stdout.readline), 10)
        assert start_line.strip() == "started"
        assert len(llama_pids()) == 1
        t_kill = time.monotonic()
        proc.send_signal(signal.SIGKILL)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    assert wait_no_llama(3) is not None, f"llama-server still running 3 s after the client died: {llama_pids()}"
    record("unload_after_client_kill_s", round(time.monotonic() - t_kill, 2))


async def test_bridge_killed():
    """A bridge that dies without cleanup (SIGKILL) still leaves no model behind."""
    assert not llama_pids()
    bridge = Bridge()
    try:
        bridge.start()
        async with OmpClient(bridge.base) as client:
            await client.connect()
            await client.wait_for("session.started", timeout=30)
            assert len(llama_pids()) == 1
            t_kill = time.monotonic()
            bridge.proc.send_signal(signal.SIGKILL)
            bridge.proc.wait()
            assert wait_no_llama(4) is not None, f"llama-server survived the bridge: {llama_pids()}"
            record("unload_after_bridge_kill_s", round(time.monotonic() - t_kill, 2))
            await client.close(graceful=False)
    finally:
        bridge.stop()
