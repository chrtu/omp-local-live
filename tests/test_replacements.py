import asyncio
import time
from types import SimpleNamespace

import pytest

from omp_local_live.config import Config
from omp_local_live.conversation import Conversation, Turn
from omp_local_live.replace import Replacements

STANDUP = "Summarize what changed since yesterday's standup, grouped by branch"


def _conversation(replacements: dict[str, str], busy: bool = False) -> tuple[Conversation, list[dict]]:
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    out = SimpleNamespace(busy=busy, clear=lambda: None)
    cfg = Config(replacements=Replacements(replacements))
    return Conversation(cfg, "http://127.0.0.1:1", "test-key", out, emit, lambda reason: None), events


async def _user_says(conv: Conversation, spoken: str) -> None:
    turn = Turn(ended_at=time.monotonic(), transcript=asyncio.create_task(asyncio.sleep(0, result=spoken)))
    conv.turns.append(turn)
    await conv._user_turn(turn)


@pytest.mark.parametrize(
    ("spoken", "delegated"),
    [
        ("Okay.", False),  # two words while an answer plays: a backchannel, even though "deploy notes now" is three
        ("tell me more", True),  # three words: a request, even though "yes" is one
    ],
)
async def test_backchannel_is_judged_on_what_was_said(spoken, delegated):
    conv, events = _conversation({"okay": "deploy notes now", "tell me more": "yes"}, busy=True)
    await _user_says(conv, spoken)
    delegations = [e["item"]["content"][0]["text"] for e in events if e["type"] == "delegation.created"]
    assert delegations == (["yes"] if delegated else [])


async def test_language_is_detected_from_what_was_said():
    conv, _ = _conversation({"guten morgen": "read the files"})
    await _user_says(conv, "guten Morgen")
    assert conv.lang == "de"


def test_trigger_alone_becomes_expansion():
    assert Replacements({"standup": STANDUP}).apply("standup") == STANDUP


def test_trigger_inside_sentence_keeps_surrounding_punctuation():
    assert Replacements({"standup": "the standup"}).apply("Standup, please.") == "the standup, please."


def test_match_is_case_insensitive():
    assert Replacements({"standup": "X"}).apply("STANDUP and Standup") == "X and X"


def test_whole_words_only():
    r = Replacements({"ok": "okay now"})
    assert r.apply("token ok") == "token okay now"
    assert r.apply("token") == "token"


def test_longest_trigger_wins():
    r = Replacements({"good morning": "GM", "good morning team": "GMT"})
    assert r.apply("Good morning team.") == "GMT."
    assert r.apply("good morning, Anna") == "GM, Anna"


def test_umlaut_trigger_matches_only_the_whole_word():
    r = Replacements({"grüße": "Liebe Grüße aus Berlin"})
    assert r.apply("Grüße, Anna") == "Liebe Grüße aus Berlin, Anna"
    assert r.apply("Grüßen") == "Grüßen"


def test_combining_mark_continues_the_word():
    r = Replacements({"cafe": "prompt"})
    assert r.apply("cafe") == "prompt"
    assert r.apply("cafe\u0301") == "cafe\u0301"
    assert r.apply("\u0301cafe") == "\u0301cafe"


def test_expansion_keeps_indentation_and_trailing_newline():
    r = Replacements({"code": "    x = 1\n    print(x)\n"})
    assert r.apply("code") == "    x = 1\n    print(x)\n"


def test_expansion_is_not_rescanned():
    r = Replacements({"standup": "daily notes", "notes": "X"})
    assert r.apply("standup") == "daily notes"


def test_no_replacements_returns_text_unchanged():
    assert Replacements({}).apply("standup") == "standup"


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"  ": "text"}, "trigger must be a non-empty string"),
        ({"standup": "  "}, "expansion must be a non-empty string"),
        ({"standup": 3}, "expansion must be a non-empty string"),
        ({"Standup": "a", "standup": "b"}, "duplicate trigger 'standup'"),
    ],
)
def test_invalid_entries_raise(mapping, message):
    with pytest.raises(ValueError, match=message):
        Replacements(mapping)


@pytest.mark.parametrize(("first", "second"), [("i", "İ"), ("İ", "i"), ("i", "ı")])
def test_triggers_the_matcher_cannot_tell_apart_raise(first, second):
    with pytest.raises(ValueError, match="duplicate trigger"):
        Replacements({first: "a", second: "b"})
