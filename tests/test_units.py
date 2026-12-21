from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest

from omp_local_live.config import Config, load_config
from omp_local_live.text import MAX_SPEECH_CHARS, SentenceSplitter, SpokenUnits, speakable, spoken

UNITS = SpokenUnits({})


def say_en(text: str) -> str:
    return spoken(text, "en", UNITS)


def say_de(text: str) -> str:
    return spoken(text, "de", UNITS)


@pytest.mark.parametrize(
    "say, text, want",
    [
        (say_de, "Die Latenz ist 5 ms.", "Die Latenz ist 5 Millisekunden."),
        (say_en, "It takes 1 GB.", "It takes 1 gigabyte."),
        (say_de, "Es sind 3,5 GB", "Es sind 3 Komma 5 Gigabyte"),
        (say_en, "Speed: 100 km/h", "Speed: 100 kilometers per hour"),
        (say_de, "Speed: 100 km/h", "Speed: 100 Kilometer pro Stunde"),
        (say_de, "Es hat 20 °C", "Es hat 20 Grad Celsius"),
        (say_de, "Bei 45° Neigung", "Bei 45 Grad Neigung"),
        (say_en, "5ms and 5 ms", "5 milliseconds and 5 milliseconds"),
        (say_en, "1 ms and 0 ms", "1 millisecond and 0 milliseconds"),
        (say_en, "Between 5-10 ms", "Between 5-10 milliseconds"),
        (say_en, "Ratio 5 - 10 ms", "Ratio 5 - 10 milliseconds"),
        (say_en, "It writes 8\u00a0GB", "It writes 8 gigabytes"),
        (say_en, "The 2 fps video is 4 GiB", "The 2 frames per second video is 4 gibibytes"),
        (say_en, "Rate 100 MB/s", "Rate 100 megabytes per second"),
        (say_en, "Mass 5 kg", "Mass 5 kilograms"),
        (say_en, "Quota 5 KB", "Quota 5 kilobytes"),
        (say_de, "Quota 5 KB", "Quota 5 Kilobyte"),
    ],
)
def test_units_are_spelled_out(say, text, want):
    assert say(text) == want


@pytest.mark.parametrize(
    "say, text, want",
    [
        (say_en, "Wait 1,0 ms", "Wait 1 point 0 millisecond"),
        (say_en, "It is 1.0 GB", "It is 1 point 0 gigabyte"),
        (say_de, "Es dauert 1,0 ms", "Es dauert 1 Komma 0 Millisekunde"),
        (say_en, "Wait 0,5 ms", "Wait 0 point 5 milliseconds"),
    ],
)
def test_singular_follows_the_numeric_value(say, text, want):
    assert say(text) == want


@pytest.mark.parametrize(
    "say, text, want",
    [
        (say_en, ".5 GB", "point 5 gigabytes"),
        (say_en, "1e-1 ms", "1e-1 ms"),
        (say_en, "2.5E+3 ms", "2.5E+3 ms"),
        (say_en, "Area 5 mm^2", "Area 5 mm2"),
    ],
)
def test_units_match_whole_numeric_tokens(say, text, want):
    assert say(text) == want


@pytest.mark.parametrize(
    "say, text",
    [
        (say_en, "Version v1.5 GB"),
        (say_en, "Set x5 ms"),
        (say_en, "It is 1,000 ms"),
        (say_en, "It is 1.000 ms"),
        (say_en, "Area 5 mm²"),
        (say_de, "Schritt 3 s"),
        (say_en, "It is 5 Mb"),
        (say_en, "Cost 5 GB/month"),
        (say_en, "Rate 5 mins"),
    ],
)
def test_units_left_alone(say, text):
    assert say(text) == text


def test_display_keeps_symbols_while_speech_spells_them_out():
    text = "Die Latenz ist 5 ms."
    assert speakable(text, UNITS) == "Die Latenz ist 5 ms."
    assert spoken(text, "de", UNITS) == "Die Latenz ist 5 Millisekunden."


@pytest.mark.parametrize(
    "text, want",
    [
        ("It is -5 °C.", "It is -5 °C."),
        ("Bei 45° Neigung", "Bei 45° Neigung"),
        ("Heat ° and ™ here", "Heat and here"),
    ],
)
def test_display_keeps_recognized_degree_symbols(text, want):
    assert speakable(text, UNITS) == want


def test_configured_pronunciation_is_said_verbatim():
    units = SpokenUnits({"GB": "five × five"})
    assert spoken("It is 1 GB.", "en", units) == "It is 1 five × five."


def test_sentence_splitter_does_not_cut_inside_a_custom_unit():
    splitter = SentenceSplitter(SpokenUnits({"fl. oz": "fluid ounces"}))
    assert splitter.feed("Use 5 fl. oz of water. Done.") == ["Use 5 fl. oz of water."]
    assert splitter.flush() == ["Done."]


def test_custom_units_apply_to_both_languages_and_override_builtins():
    units = SpokenUnits({"tok/s": "tokens per second", "GB": {"singular": "gig", "plural": "gigs"}})
    assert spoken("It runs at 12 tok/s", "en", units) == "It runs at 12 tokens per second"
    assert spoken("Es läuft mit 1 tok/s", "de", units) == "Es läuft mit 1 tokens per second"
    assert spoken("Es sind 2 GB", "de", units) == "Es sind 2 gigs"


def _load(body: str) -> Config:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "config.toml"
        path.write_text(body)
        return load_config(path)


@pytest.mark.parametrize(
    "body",
    [
        '[conversation.units]\n"" = "nothing"\n',
        '[conversation.units]\n"   " = "nothing"\n',
        '[conversation.units]\n"GB" = "   "\n',
        '[conversation.units]\n"GB" = { singular = " ", plural = "gigs" }\n',
        '[conversation.units]\n"GB" = { singular = "gig", plural = "\\t" }\n',
        '[conversation.units]\n"GB" = 5\n',
        '[conversation.units]\n"GB" = ""\n',
        '[conversation.units]\n"GB" = { singular = "gig" }\n',
        '[conversation.units]\n"GB" = { singular = "gig", plural = 3 }\n',
        "[conversation]\nunits = 5\n",
    ],
)
def test_invalid_units_config_raises(body):
    with pytest.raises(ValueError):
        _load(body)


def test_valid_units_config_loads():
    cfg = _load('[conversation.units]\n"tok/s" = "tokens per second"\n"GB" = { singular = "gig", plural = "gigs" }\n')
    assert cfg.conversation.units == {"tok/s": "tokens per second", "GB": {"singular": "gig", "plural": "gigs"}}


def test_unpunctuated_answer_is_cut_at_spaces_under_the_cap():
    text = "word " * 8_000
    splitter = SentenceSplitter(UNITS)
    pieces = splitter.feed(text) + splitter.flush()
    assert max(map(len, pieces)) <= MAX_SPEECH_CHARS
    assert len(pieces) == 3
    assert " ".join(pieces) == text.strip()


def test_forty_kilobyte_answer_splits_under_a_fifth_of_a_second():
    sentence = "The build took 3.5 seconds on 16 GB of RAM, and the tests passed. Next, check the logs: nothing failed! "
    text = (sentence * (40_000 // len(sentence) + 1))[:40_000]
    started = time.perf_counter()
    pieces = SentenceSplitter(UNITS).feed(text)
    elapsed = time.perf_counter() - started
    assert len(pieces) > 1000
    assert elapsed < 0.2, elapsed
