from __future__ import annotations

import time

import pytest

from omp_local_live.commands import CommandSpeech, find_commands
from omp_local_live.text import MAX_SPEECH_CHARS, SentenceSplitter, SpokenUnits, speech_chunks, speech_plan

UNITS = SpokenUnits({})


def run(text: str, cfg: dict | None = None, lang: str = "en", chunks: list[str] | None = None):
    cs = CommandSpeech(cfg)
    splitter = SentenceSplitter(UNITS, protect=cs.spans)
    pieces = []
    for delta in chunks or [text]:
        pieces += splitter.feed(delta)
    pieces += splitter.flush()
    cut = speech_chunks(
        pieces,
        splitter.seams,
        lang,
        UNITS,
        protect=lambda piece: cs.spans(piece, final=True),
        measure=lambda piece: cs.measure(piece, lang, UNITS),
    )
    return [(u.shown, u.speech) for u in cs.render(cut, UNITS, lang)]


def plain(text: str) -> list[tuple[str, str]]:
    """What the speech path does with command speech off."""
    splitter = SentenceSplitter(UNITS)
    pieces = splitter.feed(text) + splitter.flush()
    return [(u.shown, u.speech) for u in speech_plan(pieces, splitter.seams, "en", UNITS)]


EN_CASES = [
    ("Run `uv sync`.", [("Run uv sync.", "Run the command shown on screen.")]),
    ("`uv sync`", [("uv sync", "The command is shown on screen.")]),
    ("Use `git log --format=%H | head -n 3` to see the hash.", [("Use git log --format=%H | head -n 3 to see the hash.", "Use the command shown on screen to see the hash.")]),
    ("Run `DEBUG=1 uv run pytest` now.", [("Run DEBUG=1 uv run pytest now.", "Run the command shown on screen now.")]),
    ("Run `./scripts/build.sh --fast` now.", [("Run ./scripts/build.sh --fast now.", "Run the command shown on screen now.")]),
    ("Use `npm install` and then `npm test`.", [("Use npm install and then npm test.", "Use the commands shown on screen.")]),
    ("$ uv run pytest tests/x.py -q", [("$ uv run pytest tests/x.py -q", "The command is shown on screen.")]),
    ("#!/bin/sh", [("#!/bin/sh", "The command is shown on screen.")]),
    ("> $ npm test", [("> $ npm test", "The command is shown on screen.")]),
    (
        "> npm install is not required in the CI image.",
        [("npm install is not required in the CI image.", "The command shown on screen is not required in the CI image.")],
    ),
    ("I checked git status and it was clean.", [("I checked git status and it was clean.", "I checked the command shown on screen and it was clean.")]),
    ("Wait 5 ms, then run `uv sync`.", [("Wait 5 ms, then run uv sync.", "Wait 5 milliseconds, then run the command shown on screen.")]),
    ("Use `x --timeout=2.5` and wait 5 ms.", [("Use x --timeout=2.5 and wait 5 ms.", "Use the command shown on screen and wait 5 milliseconds.")]),
    ("Done. Run `uv sync`.", [("Done.", "Done."), ("Run uv sync.", "Run the command shown on screen.")]),
    (
        "Run `uv sync`. Then run `uv run pytest`.",
        [("Run uv sync.", "Run the command shown on screen."), ("Then run uv run pytest.", "Then run the command on screen.")],
    ),
    ("- `uv sync`\n- `uv run pytest`", [("uv sync uv run pytest", "The commands are shown on screen.")]),
    ("Run `npm test` or check `uv run pytest` now.", [("Run npm test or check uv run pytest now.", "Run the command shown on screen or check the command on screen now.")]),
    ("Run `uv sync` to install.", [("Run uv sync to install.", "Run the command shown on screen to install.")]),
    ("Run `git commit -m \"fix: x\"` now.", [("Run git commit -m \"fix: x\" now.", "Run the command shown on screen now.")]),
    (
        "Run `uv sync`\n`uv run pytest`",
        [("Run uv sync", "Run the command shown on screen"), ("uv run pytest", "The command is shown on screen.")],
    ),
    ("Edit config.toml and README.md.", [("Edit config.toml and README.md.", "Edit config.toml and README.md.")]),
    ("Set `silence_ms` to 3000.", [("Set silence_ms to 3000.", "Set silence_ms to 3000.")]),
    ("It takes `5 ms`.", [("It takes 5 ms.", "It takes 5 milliseconds.")]),
    ("The `make` target builds it.", [("The make target builds it.", "The make target builds it.")]),
    ("git is a version control system.", [("git is a version control system.", "git is a version control system.")]),
    ("I use make a lot.", [("I use make a lot.", "I use make a lot.")]),
    ("I read the git log and found the bug.", [("I read the git log and found the bug.", "I read the git log and found the bug.")]),
    ("The cargo build is green.", [("The cargo build is green.", "The cargo build is green.")]),
    ("Der git push ist fehlgeschlagen.", [("Der git push ist fehlgeschlagen.", "Der git push ist fehlgeschlagen.")]),
    ("Run git log --oneline", [("Run git log --oneline", "Run the command shown on screen")]),
    ("Run the `uv sync` command first.", [("Run the uv sync command first.", "Run the command shown on screen first.")]),
    ("The `git status -s` output is clean.", [("The git status -s output is clean.", "The command shown on screen output is clean.")]),
    ("Open `docs/README.md`.", [("Open docs/README.md.", "Open docs/README.md.")]),
    ("Use the `--force` flag.", [("Use the --force flag.", "Use the --force flag.")]),
    ("Set `__init__` now.", [("Set init now.", "Set init now.")]),
    ("Keep `x", [("Keep x", "Keep x")]),
    ("Use `   ` as the indentation example.", [("Use as the indentation example.", "Use as the indentation example.")]),
    ("Keep zqc|mdaZQ alongside `git status`.", [("Keep zqcmdaZQ alongside git status.", "Keep zqcmdaZQ alongside the command shown on screen.")]),
    ("Look at git status and the notes in README.md.", [("Look at git status and the notes in README.md.", "Look at the command shown on screen and the notes in README.md.")]),
    ("This saves time when we pass --quiet.", [("This saves time when we pass --quiet.", "This saves time when we pass --quiet.")]),
    ("The docs quote `the git status output`.", [("The docs quote the git status output.", "The docs quote the git status output.")]),
    ("Run npm test here.", [("Run npm test here.", "Run npm test here.")]),
    ("Use **git status** before switching.", [("Use git status before switching.", "Use the command shown on screen before switching.")]),
    ("Run git log --format=%h,%s to see compact history.", [("Run git log --format=%h,%s to see compact history.", "Run the command shown on screen to see compact history.")]),
    ("Try `git status` and then `npm ls` to verify setup.", [("Try git status and then npm ls to verify setup.", "Try the commands shown on screen to verify setup.")]),
    ("Example price:\n$ 3000", [("Example price:", "Example price:"), ("$ 3000", "$ 3000")]),
]

DE_CASES = [
    ("Nutze `git status`, `npm ci` und `uv sync` zur Kontrolle.", [("Nutze git status, npm ci und uv sync zur Kontrolle.", "Nutze die Kommandos auf dem Bildschirm zur Kontrolle.")]),
    ("**`git status`** ist noch nicht fertig.", [("git status ist noch nicht fertig.", "Das Kommando auf dem Bildschirm ist noch nicht fertig.")]),
    ("Führe `uv run pytest tests/x.py -q` aus.", [("Führe uv run pytest tests/x.py -q aus.", "Führe das Kommando auf dem Bildschirm aus.")]),
    ("Jetzt `uv sync` ausführen.", [("Jetzt uv sync ausführen.", "Jetzt das Kommando auf dem Bildschirm ausführen.")]),
    ("`uv sync`", [("uv sync", "Das Kommando steht auf dem Bildschirm.")]),
    ("Ich habe `pytest -k foo` ausgeführt.", [("Ich habe pytest -k foo ausgeführt.", "Ich habe das Kommando auf dem Bildschirm ausgeführt.")]),
    ("Nutze `npm test` gern.", [("Nutze npm test gern.", "Nutze das Kommando auf dem Bildschirm gern.")]),
    ("Größe: `ls -la` ist ok.", [("Größe:", "Größe:"), ("ls -la ist ok.", "Das Kommando auf dem Bildschirm ist ok.")]),
    ("Führe `npm install` und dann `npm test` aus.", [("Führe npm install und dann npm test aus.", "Führe die Kommandos auf dem Bildschirm aus.")]),
    ("Prüf mal `git status`.", [("Prüf mal git status.", "Prüf mal das Kommando auf dem Bildschirm.")]),
    ("Das ist `uv sync`.", [("Das ist uv sync.", "Das ist das Kommando auf dem Bildschirm.")]),
    ("Ich habe das Modul `git` benannt.", [("Ich habe das Modul git benannt.", "Ich habe das Modul git benannt.")]),
    ("Ich habe den `uv sync` gelesen.", [("Ich habe den uv sync gelesen.", "Ich habe das Kommando auf dem Bildschirm gelesen.")]),
    ("Starte es mit `uv run omp-local-live`.", [("Starte es mit uv run omp-local-live.", "Starte es mit dem Kommando auf dem Bildschirm.")]),
    ("Teste mit `uv run pytest -q`.", [("Teste mit uv run pytest -q.", "Teste mit dem Kommando auf dem Bildschirm.")]),
    ("Die Ausgabe von `git status -s` ist leer.", [("Die Ausgabe von git status -s ist leer.", "Die Ausgabe von dem Kommando auf dem Bildschirm ist leer.")]),
    ("Die Ausgabe vom `git status -s` ist leer.", [("Die Ausgabe vom git status -s ist leer.", "Die Ausgabe von dem Kommando auf dem Bildschirm ist leer.")]),
    ("Nach `uv sync` läuft alles.", [("Nach uv sync läuft alles.", "Nach dem Kommando auf dem Bildschirm läuft alles.")]),
    ("Starte mit `uv sync` und `uv run pytest`.", [("Starte mit uv sync und uv run pytest.", "Starte mit den Kommandos auf dem Bildschirm.")]),
]


def test_speech_cap_holds_when_command_words_tip_the_language():
    text = "`uv run a a a a a a` und " + "5h " * 5000
    assert all(len(speech) <= MAX_SPEECH_CHARS for _, speech in run(text, lang="de"))


def test_command_free_text_takes_the_language_of_its_shown_text():
    text = "Use ``a`b`` literally."
    cs = CommandSpeech()
    splitter = SentenceSplitter(UNITS, protect=cs.spans)
    pieces = splitter.feed(text) + splitter.flush()
    cut = speech_chunks(
        pieces,
        splitter.seams,
        "de",
        UNITS,
        protect=lambda piece: cs.spans(piece, final=True),
        measure=lambda piece: cs.measure(piece, "de", UNITS),
    )
    got = [u.lang for u in cs.render(cut, UNITS, "de")]
    assert got == [u.lang for u in speech_plan(pieces, splitter.seams, "de", UNITS)]


def test_command_across_a_cut_is_spoken_as_its_phrase():
    text = "Wait " + "5h " * 2042 + "then run `git status -s` and " + "5h " * 1200 + "done."
    speeches = [speech for _, speech in run(text)]
    assert not any("git status" in speech for speech in speeches)
    assert any("shown on screen" in speech for speech in speeches)


def test_two_inline_phrases_are_each_spoken_once():
    cfg = {"en": {"inline": ["zqcmdbZQ", "other"]}}
    assert run("Try `uv sync` or verify with `git status` now.", cfg=cfg) == [
        ("Try uv sync or verify with git status now.", "Try zqcmdbZQ or verify with other now.")
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("d__as dauert 5 ms.", [("das dauert 5 ms.", "das dauert 5 Millisekunden.")]),
        ("∫", []),
        ("Run `git status` now.", [("Run git status now.", "Run git status now.")]),
    ],
)
def test_disabled_rendering_matches_main(text, expected):
    assert plain(text) == expected


@pytest.mark.parametrize(("text", "expected"), EN_CASES + DE_CASES)
def test_render(text, expected):
    lang = "de" if (text, expected) in DE_CASES else "en"
    assert run(text, lang=lang) == expected


def test_configured_phrase_is_spoken_verbatim():
    cfg = {"en": {"inline": ["the 2.5 ms command"]}}
    assert run("Use `uv sync` to install 5 ms.", cfg=cfg) == [
        ("Use uv sync to install 5 ms.", "Use the 2.5 ms command to install 5 milliseconds.")
    ]


def test_commands_group_across_unspeakable_sentence():
    assert run("`uv sync`. ∫ `uv run pytest`.") == [("uv sync. uv run pytest.", "The commands are shown on screen.")]


def test_disabled_speaks_text_as_before():
    assert plain("Run `uv sync`.") == [("Run uv sync.", "Run uv sync.")]


def test_phrases_rotate_per_kind():
    cs = CommandSpeech()
    assert cs.phrase("inline") == "the command shown on screen"
    assert cs.phrase("inline") == "the command on screen"


def test_custom_phrase_replaces_only_its_kind():
    cs = CommandSpeech({"en": {"inline": ["that shell line"]}})
    assert cs.phrase("inline") == "that shell line"
    assert cs.phrase("sentence") == "The command is shown on screen."


def test_streamed_backtick_is_not_split():
    assert run("", chunks=['Run `git commit -m "fix', ': x"` ok.']) == [
        ('Run git commit -m "fix: x" ok.', "Run the command shown on screen ok.")
    ]


def test_stray_backtick_beyond_limit_does_not_block_split():
    cs = CommandSpeech()
    splitter = SentenceSplitter(UNITS, protect=cs.spans)
    sentences = splitter.feed("Stray `" + "a" * 250 + ". Done.") + splitter.flush()
    assert sentences[0].startswith("Stray `")
    assert sentences[-1] == "Done."


def test_open_backtick_stays_protected_across_chunks():
    assert run("", chunks=['Run `git commit -m "fix: ', 'x"` now.']) == [
        ('Run git commit -m "fix: x" now.', "Run the command shown on screen now.")
    ]


def test_open_backtick_does_not_protect_across_newline():
    splitter = SentenceSplitter(UNITS, protect=CommandSpeech().spans)
    assert splitter.feed("Stray `note\nNext. ") == ["Stray `note", "Next."]


def test_flush_treats_unmatched_backtick_as_literal():
    splitter = SentenceSplitter(UNITS, protect=CommandSpeech().spans)
    assert splitter.feed("Stray `note. Next. ") == []
    assert splitter.flush() == ["Stray `note.", "Next."]


def test_splitter_with_protection_stays_linear_on_adversarial_input():
    cs = CommandSpeech()
    splitter = SentenceSplitter(UNITS, protect=cs.spans)
    delta = "`uv sync`. "
    started = time.perf_counter()
    for _ in range(200_000 // len(delta)):
        splitter.feed(delta)
    splitter.flush()
    assert time.perf_counter() - started < 2


def test_find_commands_reports_spans_on_raw_text():
    text = "Run `uv sync` and git status now."
    assert [text[s:e] for s, e in find_commands(text)] == ["`uv sync`", "git status"]


def test_bare_clause_stops_before_prose_conjunction():
    text = "Run git status and README.md will confirm the branch mapping."
    assert [text[s:e] for s, e in find_commands(text)] == ["git status"]


def test_ambiguous_head_followed_by_prose_verb_is_not_a_command():
    assert find_commands("The watch supports --seconds in the old manual.") == []


def test_closed_inline_literal_survives_sentence_splitting():
    text = "The label `run examples. git status reported it` is literal."
    start = text.index("`")
    end = text.index("`", start + 1) + 1
    assert find_commands(text) == []
    assert CommandSpeech().spans(text) == [(start, end)]


def test_sentence_breaks_outside_literals_stay_unprotected():
    assert CommandSpeech().spans("Stop here. Then wait.") == []


def test_unclosed_inline_tail_is_not_scanned_as_bare_command():
    assert find_commands("`Run `uv sync` example") == []


def test_double_backtick_spans_pair_with_their_closers():
    text = "Use ``git status``. Then use ``git diff``. "
    assert [text[s:e] for s, e in find_commands(text)] == ["``git status``", "``git diff``"]
    assert [shown for shown, _ in run(text)] == ["Use git status.", "Then use git diff."]


def test_unmatched_backtick_reserves_only_its_tail():
    text = "Use `example` and run git status, but keep this ` note."
    assert [text[s:e] for s, e in find_commands(text)] == ["git status"]


def test_unfinished_backtick_is_reserved_while_streaming():
    text = "Run `uv sync"
    assert CommandSpeech().spans(text, final=False) == [(text.index("`"), len(text))]


@pytest.mark.parametrize("text", ["$ +3000", "$ €3000", "$ £3000", "$ -5", "$ 1,000.50"])
def test_prompt_amounts_are_literals(text):
    assert find_commands(text) == []


def test_prompt_with_digit_led_tool_name_stays_a_command():
    assert find_commands("$ 7z x a.zip") != []


def test_bare_clause_does_not_take_prose_after_head():
    assert find_commands("Die git Meldung --quiet ist optional.") == []


@pytest.mark.parametrize("text", ["git log --format=%h,%s", "git status --short"])
def test_bare_clause_with_subcommand_or_flag_is_detected(text):
    assert find_commands(text)


@pytest.mark.parametrize(
    "text, lang, shown",
    [
        ("Use `git diff` AND THEN `uv sync` to verify it.", "en", "Use git diff AND THEN uv sync to verify it."),
        ("Nutze `git diff` UND `uv sync` zur Kontrolle.", "de", "Nutze git diff UND uv sync zur Kontrolle."),
    ],
)
def test_connectors_join_commands_in_any_case(text, lang, shown):
    assert [s for s, _ in run(text, lang=lang)] == [shown]


def test_unit_word_cannot_collide_with_placeholder_stem():
    parts = CommandSpeech().render([("Use `git status` and wait 5 ms.", False)], SpokenUnits({"ms": "zqcmdaZQ"}), "en")
    assert [p.speech for p in parts] == ["Use the command shown on screen and wait 5 zqcmdaZQ."]


@pytest.mark.parametrize(
    "text, lang, phrase",
    [
        ("Use `git status`, and then `git diff` to check the tree.", "en", "the commands"),
        ("Use `git status` and  then `git diff` to check the tree.", "en", "the commands"),
        ("Use `git status`,  and then `git diff` to check the tree.", "en", "the commands"),
        ("Verwende `git status` und dann `git diff` um den Baum zu prüfen.", "de", "die Kommandos"),
        ("Verwende `git status` danach `git diff` um den Baum zu prüfen.", "de", "die Kommandos"),
    ],
)
def test_connected_commands_collapse_to_one_plural_phrase(text, lang, phrase):
    speech = CommandSpeech().render([(text, False)], UNITS, lang)[0].speech
    assert speech.count(phrase) == 1
    assert "git status" not in speech and "git diff" not in speech


@pytest.mark.parametrize("head", ["cargo", "pnpm", "yarn", "bun"])
def test_bare_test_subcommand_is_detected(head):
    text = f"Run {head} test now."
    assert [text[s:e] for s, e in find_commands(text)] == [f"{head} test"]


def test_npm_test_in_prose_stays_spoken_but_inline_is_detected():
    assert find_commands("Run npm test here.") == []
    text = "Run `npm test` here."
    assert [text[s:e] for s, e in find_commands(text)] == ["`npm test`"]


def test_test_word_with_flag_is_detected_and_plain_prose_is_not():
    text = "Run test -f README.md now."
    assert [text[s:e] for s, e in find_commands(text)] == ["test -f README.md"]
    assert find_commands("I will test the code.") == []


@pytest.mark.parametrize("code", ["x = y | z", "string | undefined", "threshold < 0.5", "a && b", "./src/app.py", "/etc/hosts"])
def test_code_and_paths_in_backticks_are_not_commands(code):
    assert find_commands(f"Look at `{code}` here.") == []


@pytest.mark.parametrize("command", ["cat a.log | grep error", "./gradlew build", "echo hi > out.txt"])
def test_inline_shell_with_a_known_head_or_script_is_a_command(command):
    text = f"Look at `{command}` here."
    assert [text[s:e] for s, e in find_commands(text)] == [f"`{command}`"]


@pytest.mark.parametrize("line", ["$ silence_ms", "$ src/main.py", "$ --offline"])
def test_prompt_literal_is_not_a_command(line):
    assert find_commands(f"Run this:\n{line}\nDone.") == []


@pytest.mark.parametrize("line", ["$ ls", "$ 7z x archive.7z", "$ ls -la"])
def test_prompt_command_is_detected(line):
    text = f"Run this:\n{line}\nDone."
    assert [text[s:e] for s, e in find_commands(text)] == [line]


@pytest.mark.parametrize("unit", ["git ", "`uv sync` ", "run pytest tests/x.py -q, ", "git🙂", "git)", "git,", "> "])
def test_find_commands_stays_linear_on_adversarial_input(unit):
    text = unit * (200_000 // len(unit))
    started = time.perf_counter()
    find_commands(text)
    assert time.perf_counter() - started < 2


def test_literal_placeholder_stem_is_spoken_verbatim():
    assert run("The zqcmd flag goes with `git status` today.") == [
        ("The zqcmd flag goes with git status today.", "The zqcmd flag goes with the command shown on screen today.")
    ]


def test_render_stays_linear_when_text_contains_placeholder_stem():
    text = "zqcmd" + "x" * 200_000 + " alongside `git status`."
    started = time.perf_counter()
    parts = CommandSpeech().render([(text, False)], UNITS, "en")
    assert time.perf_counter() - started < 2
    assert "git status" not in parts[0].speech
