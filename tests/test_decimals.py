from __future__ import annotations

import pytest

from omp_local_live.text import SpokenUnits, speakable, spoken

UNITS = SpokenUnits({})


@pytest.mark.parametrize(
    "lang, text, want",
    [
        ("en", "The ratio is 3.14.", "The ratio is 3 point 14."),
        ("de", "Wert 2,5 und 3,5.", "Wert 2 Komma 5 und 3 Komma 5."),
        ("en", "pi is 3.14 and 2.5x faster", "pi is 3 point 14 and 2.5x faster"),
        ("en", "It is -0.5 degrees", "It is -0 point 5 degrees"),
        ("en", "See https://example.com/v3.5/ and 3.5 GB", "See https://example.com/v3.5/ and 3 point 5 gigabytes"),
    ],
)
def test_decimals_are_spelled_out(lang, text, want):
    assert spoken(text, lang, UNITS) == want


@pytest.mark.parametrize(
    "text",
    [
        "Released 21.12.2026.",
        "Version 3.12.1 ships",
        "Host 192.168.0.1 is up",
        "Use v1.5 today",
        "Open file2.txt now",
        "Tag abc3.5 done",
        "Scientific 2.5E+3 ms",
        "It is 1,000 people",
        "It is 1,000,000 people",
        "It is 12.345 items",
        "Stop in 2026. Then go",
        "Es ist 5. Dann",
        "Leading .5 stays",
        "See https://example.com/3.5/page",
    ],
)
def test_decimals_left_alone(text):
    assert spoken(text, "en", UNITS) == text


def test_display_keeps_decimal_separators():
    assert speakable("Es sind 3,5 GB", UNITS) == "Es sind 3,5 GB"
    assert speakable("3.5 GB", UNITS) == "3.5 GB"
    assert spoken("3.5 GB", "en", UNITS) == "3 point 5 gigabytes"
    assert spoken("3,5 GB", "de", UNITS) == "3 Komma 5 Gigabyte"


def test_custom_unit_word_is_said_verbatim_but_its_number_is_spelled():
    units = SpokenUnits({"tok/s": "3.5 tokens per second"})
    assert spoken("Rate 2 tok/s", "en", units) == "Rate 2 3.5 tokens per second"
    assert spoken("Rate 3.5 tok/s", "en", units) == "Rate 3 point 5 3.5 tokens per second"


@pytest.mark.parametrize(
    "text, want",
    [
        ("See https://example.com/firmware-3.5MB.zip now.", "See https://example.com/firmware-3.5MB.zip now."),
        ("Get www.example.com/a-3.5MB.zip", "Get www.example.com/a-3.5MB.zip"),
        ("Open http://h/x?y=3.5GB&z=2.0 end", "Open http://h/x?y=3.5GB&z=2.0 end"),
        ("Use v3.12. Today", "Use v3.12. Today"),
        ("Version 1.2.3 works", "Version 1.2.3 works"),
        ("Release 3.12 is available.", "Release 3 point 12 is available."),
    ],
)
def test_urls_and_versions_are_not_spelled(text, want):
    assert spoken(text, "en", UNITS) == want


@pytest.mark.parametrize(
    "text, want",
    [
        ("See <https://x.org>. Next", "See https://x.org. Next"),
        ("Go to http://[::1] now", "Go to http://[::1] now"),
        ("Read https://x.org/a_(b). Then", "Read https://x.org/a_(b). Then"),
        ("Go to https://x.org/a__b__c now", "Go to https://x.org/a__b__c now"),
        ("**https://x.org**", "https://x.org"),
    ],
)
def test_urls_keep_their_text_and_drop_surrounding_markup_and_brackets(text, want):
    assert speakable(text, UNITS) == want
    assert spoken(text, "en", UNITS) == want
