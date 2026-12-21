from __future__ import annotations

import random
import re
import time

import pytest

from omp_local_live.commands import CommandSpeech
from omp_local_live.text import MAX_SPEECH_CHARS, SentenceSplitter, SpokenUnits, speech_plan

UNITS = SpokenUnits({"fl. oz": "fluid ounces"})
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|(?<=[:;])\s+|\n+")


class NaiveSplitter:
    """Recomputes every span over the whole pending text at each cut, as the splitter did before resumable scans."""

    def __init__(self, units: SpokenUnits, soft_limit: int = 160, protect=None):
        self.buf = ""
        self.units = units
        self.soft_limit = soft_limit
        self.protect = protect or (lambda buf, final: [])

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        return self._cut(final=False)

    def _cut(self, final: bool) -> list[str]:
        out = []
        while True:
            spans = self.units.spans(self.buf) + self.protect(self.buf, final)
            m = _SENTENCE_END.search(self.buf)
            while m and any(start < m.start() < end for start, end in spans):
                m = _SENTENCE_END.search(self.buf, m.start() + 1)
            if m and m.start() > 0:
                out.append(self.buf[: m.start()].strip())
                self.buf = self.buf[m.end():]
                continue
            if len(self.buf) > self.soft_limit:
                cut = self.buf.rfind(", ", 0, self.soft_limit)
                if cut > 20 and not any(start < cut + 1 < end for start, end in spans):
                    out.append(self.buf[: cut + 1].strip())
                    self.buf = self.buf[cut + 2:]
                    continue
            break
        return [s for s in out if s]

    def flush(self) -> list[str]:
        out = self._cut(final=True)
        rest, self.buf = self.buf.strip(), ""
        return out + ([rest] if rest else [])


@pytest.mark.parametrize("soft_limit", [-60, -10, 0, 30])
def test_feed_and_flush_match_main_for_any_soft_limit(soft_limit):
    text = "a" * 25 + ", " + "b" * 25 + ", " + "c" * 48
    main = NaiveSplitter(UNITS, soft_limit=soft_limit)
    split = SentenceSplitter(UNITS, soft_limit=soft_limit)
    assert split.feed(text) == main.feed(text)
    assert split.flush() == main.flush()


def test_flush_without_protection_skips_the_final_rescan():
    scanned = []

    class CountingUnits(SpokenUnits):
        def spans(self, text):
            scanned.append(text)
            return super().spans(text)

    split = SentenceSplitter(CountingUnits({"fl. oz": "fluid ounces"}))
    assert split.feed("Take 5 fl. oz") == []
    scanned.clear()
    assert split.flush() == ["Take 5 fl. oz"]
    assert scanned == []


def test_negative_soft_limit_cuts_by_pending_text_length():
    text = "a" * 25 + ", " + "b" * 25 + ", " + "c" * 48
    split = SentenceSplitter(UNITS, soft_limit=-60)
    assert split.feed(text) == ["a" * 25 + ","]
    assert split.flush() == ["b" * 25 + ", " + "c" * 48]


def closed_backticks(buf: str, final: bool) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"`[^`]*`", buf)]


def open_until_final(buf: str, final: bool) -> list[tuple[int, int]]:
    """An unmatched backtick protects the rest of the text while streaming; at flush it is literal."""
    if final or buf.count("`") % 2 == 0:
        return []
    return [(buf.rfind("`"), len(buf))]


PROTECTS = {"none": None, "closed": closed_backticks, "open": open_until_final}
TOKENS = [
    "Run", "git", "commit", "fl.", "oz", "`uv sync`", "`a. b`", "`open", "x:", "y;", "ok.", "wait?", "end!",
    "a,", ",", "5", "GB", "...", '"q"', "(p)", "fix:", "\n",
]
SEPARATORS = [" ", "", "\n", "  "]


def random_text(rng: random.Random) -> str:
    return "".join(rng.choice(TOKENS) + rng.choice(SEPARATORS) for _ in range(rng.randint(1, 40)))


def random_chunks(text: str, rng: random.Random) -> list[str]:
    chunks, i = [], 0
    while i < len(text):
        n = rng.randint(1, 12)
        chunks.append(text[i : i + n])
        i += n
    return chunks


def run(splitter, chunks: list[str]) -> list[str]:
    out = []
    for chunk in chunks:
        out += splitter.feed(chunk)
    return out + splitter.flush()


@pytest.mark.parametrize("protect_name", ["none", "closed"])
def test_resumable_splitter_matches_full_rescan_on_random_streams(protect_name):
    protect = PROTECTS[protect_name]
    rng = random.Random(f"splitter-{protect_name}")
    for _ in range(300):
        text = random_text(rng)
        chunks = random_chunks(text, rng)
        expected = run(NaiveSplitter(UNITS, protect=protect), chunks)
        assert run(SentenceSplitter(UNITS, protect=protect), chunks) == expected, (text, chunks)


def test_open_span_is_rescanned_at_flush():
    splitter = SentenceSplitter(UNITS, protect=open_until_final)
    assert splitter.feed("Run `uv. ") == []
    assert splitter.feed("Sync") == []
    assert splitter.flush() == ["Run `uv.", "Sync"]


def test_streamed_protected_command_in_small_chunks_stays_linear():
    text = "git " * 50_000
    chunks = [text[i : i + 1024] for i in range(0, len(text), 1024)]
    splitter = SentenceSplitter(UNITS, protect=CommandSpeech().spans)
    started = time.perf_counter()
    out = run(splitter, chunks)
    elapsed = time.perf_counter() - started
    assert max(map(len, out)) <= MAX_SPEECH_CHARS
    assert " ".join(out) == text.strip()
    assert elapsed < 2.0, elapsed


def test_single_feed_of_long_command_text_stays_linear():
    text = 'git commit -m "fix item" ' * 7_700
    splitter = SentenceSplitter(UNITS, protect=CommandSpeech().spans)
    started = time.perf_counter()
    out = splitter.feed(text) + splitter.flush()
    elapsed = time.perf_counter() - started
    assert max(map(len, out)) <= MAX_SPEECH_CHARS
    assert " ".join(out) == text.strip()
    assert elapsed < 2.0, elapsed


def test_repeated_spoken_sentences_with_commands_split_each_sentence():
    text = "Run `uv sync` first. " * 9_000
    splitter = SentenceSplitter(UNITS, protect=CommandSpeech().spans)
    started = time.perf_counter()
    out = splitter.feed(text) + splitter.flush()
    elapsed = time.perf_counter() - started
    assert out == ["Run `uv sync` first."] * 9_000
    assert elapsed < 2.0, elapsed


def test_comma_cuts_do_not_search_again_past_a_far_sentence_end():
    # The first sentence end lies beyond the cap, so every short comma cut used to search the same far end again.
    text = ("x" * 25 + ", ") * 8000 + ". End. X"
    start = time.perf_counter()
    SentenceSplitter(UNITS).feed(text)
    assert time.perf_counter() - start < 1.0


def speech_pieces(text: str, **kwargs) -> list[str]:
    splitter = SentenceSplitter(UNITS, **kwargs)
    pieces = splitter.feed(text) + splitter.flush()
    return [u.speech for u in speech_plan(pieces, splitter.seams, "en", UNITS)]


def test_spoken_units_that_grow_are_cut_to_the_cap():
    # The splitter caps the text, but "ms" is spelled out to a longer speech, so the speech needs its own cap.
    speeches = speech_pieces("5 ms " * 4500)
    assert speeches and all(len(s) <= MAX_SPEECH_CHARS for s in speeches)


def test_protected_url_longer_than_the_cap_is_cut_to_the_cap():
    url = "https://example.com/" + "a" * (MAX_SPEECH_CHARS)
    speeches = speech_pieces(url + " done.", protect=CommandSpeech().spans)
    assert all(len(s) <= MAX_SPEECH_CHARS for s in speeches)


def test_soft_limit_comma_cut_never_exceeds_the_cap():
    speeches = speech_pieces(("x" * 99 + ", ") * 200, soft_limit=17000)
    assert all(len(s) <= MAX_SPEECH_CHARS for s in speeches)
