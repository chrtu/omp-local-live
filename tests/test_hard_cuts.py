import unicodedata

from omp_local_live.text import MAX_SPEECH_CHARS, SentenceSplitter, SpokenUnits, join_shown, speech_plan

UNITS = SpokenUnits({})


def split_answer(text: str):
    splitter = SentenceSplitter(UNITS)
    pieces = splitter.feed(text) + splitter.flush()
    return speech_plan(pieces, splitter.seams, "en", UNITS)


def test_word_longer_than_cap_is_transcribed_without_inserted_space():
    word = "x" * (MAX_SPEECH_CHARS + 1)
    assert join_shown(split_answer(word)) == word


def test_decimal_split_by_cap_stays_whole_in_speech_and_display():
    text = "x" * (MAX_SPEECH_CHARS - 3) + ":3.5"
    utts = split_answer(text)
    assert join_shown(utts) == text
    assert utts[-1].shown == "3.5"
    assert utts[-1].speech == "3 point 5"


def test_cap_after_whitespace_still_joins_with_a_space():
    text = "a" * 16000 + "\t" + "b" * 1000
    assert join_shown(split_answer(text)) == "a" * 16000 + " " + "b" * 1000


def test_cut_never_separates_a_combining_mark_from_its_base():
    text = "x" * (MAX_SPEECH_CHARS - 1) + "e\u0301" + "y" * 5
    utts = split_answer(text)
    assert all(not unicodedata.category(u.shown[0]).startswith("M") for u in utts)
    assert join_shown(utts) == unicodedata.normalize("NFC", text)
