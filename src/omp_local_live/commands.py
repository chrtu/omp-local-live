"""Finds shell commands in answer text so speech can say a phrase instead of reading them out. Pure: no I/O.

Unbackticked commands are muted only with a known subcommand or a flag: a false positive would drop prose from
speech for good, a false negative just reads a command aloud.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_left
from dataclasses import dataclass
from itertools import product

from .text import SpokenUnits, Utterance, detect_language, speakable, spoken

log = logging.getLogger(__name__)

TOOL_HEADS = frozenset(
    "git npm npx pnpm yarn bun uv uvx pip pip3 pipx poetry cargo rustup docker docker-compose kubectl helm curl wget "
    "ssh scp rsync sudo brew gh omp pytest python python3".split()
)
AMBIGUOUS_HEADS = frozenset("ls cd cat grep find make sed awk tar go node env echo export source time open watch cp mv rm chmod test".split())
_SUBCOMMAND_WORDS = {
    "git": "status log diff add commit push pull fetch checkout switch rebase merge stash clone reset restore show branch tag",
    "npm": "install i add run build start dev ci",
    "pnpm": "install i add run build start dev ci test",
    "yarn": "install i add run build start dev ci test",
    "bun": "install i add run build start dev ci test",
    "uv": "sync run add remove lock pip tool venv",
    "pip": "install uninstall freeze",
    "pip3": "install uninstall freeze",
    "cargo": "build run check add test",
    "docker": "run build compose ps logs exec pull push",
    "kubectl": "get apply describe logs delete",
    "brew": "install update upgrade",
    "gh": "pr issue repo run",
}
SUBCOMMANDS = {head: frozenset(words.split()) for head, words in _SUBCOMMAND_WORDS.items()}

_PROMPT = re.compile(r"^[ \t]*(?:>[ \t]*)*(?:[$%][ \t]+|(?=#!))(\S[^\n]*)", re.MULTILINE)
_TICKS = re.compile(r"`+")
_BARE = re.compile(
    r"(?<![\w./-])(" + "|".join(sorted(TOOL_HEADS | AMBIGUOUS_HEADS, key=len, reverse=True)) + r")(?![\w./-])"
)
_SPACES = re.compile(r"[ \t]*")
_CLAUSE_BAD = re.compile(r"[^\w./=:@%+~,-]")
_CLAUSE_OPS = frozenset(["||", "&&", "|", ">", ">>", "2>&1", "<"])
_JOINS = frozenset("and or then und oder dann danach sowie".split())
_PUNCT = ".,;:!?*"
_NOT_PATH = frozenset({"e.g", "i.e"})
_NUMBER = re.compile(r"[+-]?[€$£¥]?\d[\d.:,/+-]*[€$£¥]?")
_ANCHORS = ("./", "../", "~/", "/", "#!")
_LITERAL = re.compile(r"[._/]")
_FLAG = re.compile(r"--?[A-Za-z][\w-]*(=\S*)?")
_ENV = re.compile(r"[A-Z_][A-Z0-9_]*=\S*")
_OPERATOR = re.compile(r"\|\||&&|\||;|>>?|\$\(|<")
_WORDS = re.compile(r"[^\W\d_]+")
_WORD_CHAR = re.compile(r"\w")
_OPEN_TAIL = 200
_ARTICLES = frozenset("the a an this that these those der die das den dem des ein eine einen einem einer eines".split())
_DETERMINERS = _ARTICLES | frozenset(
    "my your our their his her its some mein meine meinen meinem dein deine deinen deinem unser unsere".split()
)
_DATIVE_PREPOSITIONS = frozenset("mit von nach bei aus zu an auf in unter".split())
_CONTRACTIONS = {"vom": "von", "zum": "zu"}
_INLINE_KINDS = ("inline", "inline_plural", "inline_dative", "inline_plural_dative")
_STEM = "zqcmd"
_NON_LETTER = re.compile(r"[^a-z]")
_JOIN = r"(?i:and\s+then|und\s+dann|and|then|or|und|dann|oder|sowie|danach)"
_CONNECTOR = rf"(?:\s*,\s*(?:{_JOIN}\s+)?|\s+{_JOIN}\s+)"

DEFAULT_PHRASES = {
    "en": {
        "inline": ["the command shown on screen", "the command on screen", "that command on screen"],
        "inline_plural": ["the commands shown on screen", "the commands on screen"],
        "sentence": ["The command is shown on screen.", "See the command on screen."],
        "sentence_plural": ["The commands are shown on screen.", "See the commands on screen."],
    },
    "de": {
        "inline": ["das Kommando auf dem Bildschirm", "das Kommando vom Bildschirm", "das Kommando auf dem Display"],
        "inline_plural": ["die Kommandos auf dem Bildschirm", "die Kommandos vom Bildschirm"],
        "inline_dative": ["dem Kommando auf dem Bildschirm", "dem Kommando vom Bildschirm", "dem Kommando auf dem Display"],
        "inline_plural_dative": ["den Kommandos auf dem Bildschirm", "den Kommandos vom Bildschirm"],
        "sentence": ["Das Kommando steht auf dem Bildschirm.", "Das Kommando siehst du auf dem Bildschirm."],
        "sentence_plural": ["Die Kommandos stehen auf dem Bildschirm.", "Die Kommandos siehst du auf dem Bildschirm."],
    },
}


def _is_command(cand: str, *, prompt: bool = False, bare: bool = False, determined: bool = False) -> bool:
    """Whether `cand` is a shell command: what follows a prompt sign (`prompt`), words in prose (`bare`, `determined`
    when an article or possessive precedes them), or else an inline code span."""
    toks = cand.split()
    if not toks:
        return False
    first = toks[0]
    if _NUMBER.fullmatch(first) or first.rstrip(".") in _NOT_PATH:
        return False
    anchored = first.startswith(_ANCHORS)
    flag = any(_FLAG.fullmatch(t) for t in toks)
    if prompt:
        # A prompt line usually holds a command, but `$ silence_ms` or `$ src/main.py` are literals, not executables.
        ok = anchored or first in TOOL_HEADS | AMBIGUOUS_HEADS or not (first[0] == "-" or _LITERAL.search(first))
    elif len(toks) == 1:
        ok = False  # one word names a thing, a path included: `git`, `./src/app.py`
    elif bare:
        ok = flag or (toks[1] in SUBCOMMANDS.get(first, ()) and not determined)
    else:
        # An operator is no evidence by itself: `x = a | b` and `n < 5` are code, not shell.
        piped = first in AMBIGUOUS_HEADS and _OPERATOR.search(cand) is not None
        ok = flag or anchored or first in TOOL_HEADS or _ENV.fullmatch(first) is not None or piped
    if not ok:
        log.debug("not a command: %r", cand)
    return ok


class _Tokens:
    """Whitespace tokens of one text, located by bisect, so a clause never re-scans a long token: a bare head inside
    `git🙂git🙂…` would otherwise re-read the whole token for every head."""

    def __init__(self, text: str):
        self.text = text
        self.ws = [m.start() for m in re.finditer(r"\s", text)]
        self.bad = [m.start() for m in _CLAUSE_BAD.finditer(text)]
        self._core_end: dict[int, int] = {}
        self._shape: dict[int, tuple[str, bool]] = {}

    def token(self, s: int) -> tuple[int, int, bool]:
        """End of the token at `s`, end of its core without trailing punctuation, and whether the core is clause-like."""
        k = bisect_left(self.ws, s)
        e = self.ws[k] if k < len(self.ws) else len(self.text)
        c = self._core_end.get(e)
        if c is None:
            c = e
            while c and self.text[c - 1] in _PUNCT:
                c -= 1
            self._core_end[e] = c
        c = max(c, s)
        j = bisect_left(self.bad, s)
        valid = j == len(self.bad) or self.bad[j] >= c or (c - s <= 4 and self.text[s:c] in _CLAUSE_OPS)
        return e, c, valid

    def shape(self, s: int, c: int) -> tuple[str, bool]:
        """The core and whether it marks a command on its own: a flag, an operator, or a path. Memoized per token."""
        r = self._shape.get(s)
        if r is None:
            core = self.text[s:c]
            free = bool(
                _FLAG.fullmatch(core) or _OPERATOR.fullmatch(core) or (("/" in core or "." in core) and core not in _NOT_PATH)
            )
            r = self._shape[s] = (core, free)
        return r

    def next_start(self, e: int) -> int | None:
        p = _SPACES.match(self.text, e).end()
        return p if p < len(self.text) and not self.text[p].isspace() else None


def _clause_end(tk: _Tokens, start: int, head: str) -> tuple[int | None, int]:
    """End of the bare clause headed at `start`: runs over command-like tokens, cut after the last flag, path or
    subcommand, so trailing prose ("... and it was clean") stays out. Also returns where the scan stopped, so the
    caller resumes there and no token is scanned twice."""
    end, pos, i, s = None, start, 0, start
    while True:
        e, c, valid = tk.token(s)
        if not valid or c == s:
            break
        if i:
            core, free = tk.shape(s, c)
            if core.lower() in _JOINS:
                break
            cmd = free or (i == 1 and core in SUBCOMMANDS.get(head, ()))
            if not cmd:
                # A word right after the head that is no subcommand, flag or path is prose ("git Meldung --quiet").
                if i == 1:
                    break
                nxt = tk.next_start(e)
                if nxt is None or not tk.shape(nxt, tk.token(nxt)[1])[1]:
                    break
            elif not _OPERATOR.fullmatch(core):
                end = c
        pos, i = e, i + 1
        if c != e:
            break
        s = tk.next_start(e)
        if s is None:
            break
    return end, pos


def _code_spans(text: str) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Backtick spans per line as (start, end, delimiter length), and per line the earliest unclosed opener with the
    line end. A run closes at the next run of the same length, as in markdown, so ``a`b`` is one span."""
    closed, unclosed = [], []
    line_start = 0
    while line_start <= len(text):
        line_end = text.find("\n", line_start)
        line_end = len(text) if line_end < 0 else line_end
        runs = [m.span() for m in _TICKS.finditer(text, line_start, line_end)]
        next_same, seen = [None] * len(runs), {}
        for k in range(len(runs) - 1, -1, -1):
            n = runs[k][1] - runs[k][0]
            next_same[k], seen[n] = seen.get(n), k
        first_open = None
        i = 0
        while i < len(runs):
            s, e = runs[i]
            j = next_same[i]
            if j is None:
                first_open = first_open if first_open is not None else s
                i += 1
            else:
                closed.append((s, runs[j][1], e - s))
                i = j + 1
        if first_open is not None:
            unclosed.append((first_open, line_end))
        line_start = line_end + 1
    return closed, unclosed


def _scan(text: str, final: bool) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Command spans and closed inline literal spans in `text`, as (start, end); inline spans include their backticks.
    With `final=False` (streaming) an unclosed backtick near the end counts as a command candidate too, so the
    sentence splitter waits for it."""
    spans: list[tuple[int, int]] = []
    literals: list[tuple[int, int]] = []
    covered = bytearray(len(text))

    def reserve(start: int, end: int) -> None:
        covered[start:end] = b"\x01" * (end - start)

    def take(start: int, end: int) -> None:
        spans.append((start, end))
        reserve(start, end)

    def taken(start: int, end: int) -> bool:
        return covered.find(1, start, end) != -1

    for m in _PROMPT.finditer(text):
        if _is_command(m.group(1), prompt=True):
            take(m.start(), m.start(1) + len(m.group(1).rstrip()))
    closed, unclosed = _code_spans(text)
    if not final and unclosed and unclosed[-1][1] == len(text):
        p = unclosed[-1][0]
        if len(text) - p <= _OPEN_TAIL and not taken(p, len(text)):
            take(p, len(text))
    for s, e, n in closed:
        if taken(s, e):
            continue
        if _is_command(text[s + n : e - n]):
            take(s, e)
        else:
            reserve(s, e)
            literals.append((s, e))
    for p, line_end in unclosed:
        reserve(p, line_end)
    tk = _Tokens(text)
    pos = 0
    while m := _BARE.search(text, pos):
        if taken(m.start(), m.end()):
            pos = m.end()
            continue
        end, stop = _clause_end(tk, m.start(), m.group(1))
        pos = max(stop, m.end())
        if end is not None and _is_command(text[m.start() : end], bare=True, determined=_word_before(text, m.start()) in _DETERMINERS):
            take(m.start(), end)
    return sorted(spans), literals


def find_commands(text: str, final: bool = True) -> list[tuple[int, int]]:
    """Command spans in `text` as (start, end). Inline spans include their backticks."""
    return _scan(text, final)[0]


def _letters(i: int) -> str:
    """Lowercase letters for an index (0 -> a, 26 -> aa). Placeholders must survive the speech cleanup, so no digits."""
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(97 + r) + s
    return s


def _word_before(text: str, pos: int) -> str:
    """The lowercased word right before `pos`, skipping spacing; empty when none."""
    end = pos
    while end and text[end - 1].isspace():
        end -= 1
    start = end
    while start and _WORD_CHAR.match(text, start - 1):
        start -= 1
    return text[start:end].lower()


def _inline_pattern(ph: str, german: bool) -> re.Pattern:
    """A placeholder run with the article before it and "command(s)" after it: the phrase replaces all of it and brings its
    own article. German also takes "vom"/"zum", which the phrase expands to "von"/"zu"; elsewhere that alternative
    matches nothing."""
    articles = "|".join(sorted(_ARTICLES, key=len, reverse=True))
    contraction = "vom|zum" if german else "(?!)"
    return re.compile(
        rf"(?:(?<!\w)(?:(?P<pre>(?i:{articles}))|(?P<contr>(?i:{contraction})))\s+)?"
        rf"(?P<body>{ph}(?:{_CONNECTOR}{ph})+|{ph})(?:\s+(?P<post>(?i:commands?))(?!\w))?"
    )


def _opens_sentence(text: str, pos: int) -> bool:
    """True when only markup or spacing precedes `pos`; scans back only to the previous word character."""
    while pos and not _WORD_CHAR.match(text, pos - 1):
        pos -= 1
    return pos == 0


def _borderless(s: str) -> bool:
    return all(s[:k] != s[-k:] for k in range(1, len(s)))


def _stem(letters: str) -> str:
    """Placeholder stem absent from `letters`, so a placeholder cannot match text. Without a border, it cannot overlap
    raw text at a seam, where the match would start one letter early."""
    if _STEM not in letters:
        return _STEM
    width = len(_STEM)
    seen = {letters[i : i + width] for i in range(len(letters) - width + 1)}
    return next(c for c in map("".join, product("abcdefghijklmnopqrstuvwxyz", repeat=width)) if c not in seen and _borderless(c))


@dataclass(frozen=True)
class _Sentence:
    masked: str
    marks: dict[str, str]  # placeholder -> verbatim span text
    ph_re: re.Pattern | None
    prose: str
    command_only: bool


class CommandSpeech:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enabled = cfg.get("enabled", True)
        self.phrases = {lang: {**table, **cfg.get(lang, {})} for lang, table in DEFAULT_PHRASES.items()}
        self._rotation: dict[tuple[str, str], int] = {}
        # A phrase replaces a span, so the longest one bounds what a span adds to its piece's speech.
        self._longest = max(len(p) for table in self.phrases.values() for kind in _INLINE_KINDS for p in table.get(kind, ()))

    def spans(self, buf: str, final: bool = False) -> list[tuple[int, int]]:
        """Command and closed inline literal spans for the sentence splitter, which must not cut inside them.
        Streaming (`final=False`) keeps an unclosed backtick protected; the final cut treats it as literal text."""
        commands, literals = _scan(buf, final)
        return sorted(commands + literals)

    def measure(self, text: str, lang: str, units: SpokenUnits) -> int:
        """Speech length of `text` as `render` speaks it, for the speech cap: the language comes from the prose, as in
        render, and each command may become a phrase of at most `_longest`."""
        s = self._sentence(text, units)
        tongue = detect_language(speakable(s.prose, units), lang)
        return len(spoken(s.masked, tongue, units)) + len(s.marks) * self._longest

    def phrase(self, kind: str, lang: str = "en") -> str:
        options = self.phrases[lang][kind]
        n = self._rotation.get((lang, kind), 0)
        self._rotation[(lang, kind)] = n + 1
        return options[n % len(options)]

    def render(self, chunks: list[tuple[str, bool]], units: SpokenUnits, lang: str) -> list[Utterance]:
        """What each cut piece from `speech_chunks` shows and speaks. A run of command-only pieces is one phrase, and
        a run never crosses a hard cut, which must join its pieces without a space."""
        out: list[Utterance] = []
        group: list[_Sentence] = []
        group_seam = False
        spoken_count = 0
        for raw, seam in chunks:
            s = self._sentence(raw, units)
            spoken_count += len(s.marks)
            if s.command_only:
                if group and seam:
                    out.append(self._group_part(group, group_seam, units, lang))
                    group = []
                if not group:
                    group_seam = seam
                group.append(s)
                continue
            if group:
                out.append(self._group_part(group, group_seam, units, lang))
                group = []
            out.append(self._part(s, seam, units, lang))
        if group:
            out.append(self._group_part(group, group_seam, units, lang))
        if spoken_count:
            log.info("%d command(s) in answer spoken as phrases", spoken_count)
        return out

    def _sentence(self, raw: str, units: SpokenUnits) -> _Sentence:
        spans = find_commands(raw)
        if not spans:
            return _Sentence(raw, {}, None, raw, False)
        # Speech cleanup drops symbols, so "zqc|md" would normalize into a placeholder: choose the stem on the letters-only text.
        # Spoken unit words join the speech, so they must not form a placeholder either.
        stem = _stem(_NON_LETTER.sub("", f"{raw} {units.words()}".lower()))
        marks: dict[str, str] = {}
        pieces, pos = [], 0
        for i, (start, end) in enumerate(spans):
            ph = f"{stem}{_letters(i)}ZQ"
            pieces += [raw[pos:start], ph]
            pos = end
            text = raw[start:end]
            ticks = len(text) - len(text.lstrip("`"))
            marks[ph] = text[ticks : len(text) - ticks] if ticks else text
            log.debug("command -> %r", marks[ph])
        pieces.append(raw[pos:])
        masked = "".join(pieces)
        ph_re = re.compile(f"{stem}[a-z]+ZQ")
        prose = ph_re.sub(" ", masked)
        # "Run `uv sync`." is not command-only: replacing the verb would turn an instruction into a claim.
        return _Sentence(masked, marks, ph_re, prose, command_only=not _WORDS.search(prose))

    @staticmethod
    def _shown(s: _Sentence, units: SpokenUnits) -> str:
        text = speakable(s.masked, units)
        return s.ph_re.sub(lambda m: s.marks[m.group()], text) if s.marks else text

    def _part(self, s: _Sentence, seam: bool, units: SpokenUnits, lang: str) -> Utterance:
        tongue = detect_language(speakable(s.prose, units), lang)
        # Normalize before restoring phrases, so configured phrases are spoken verbatim, not read as prose.
        text = spoken(s.masked, tongue, units)
        if s.marks:
            ph = s.ph_re.pattern

            def phrase_at(m: re.Match) -> str:
                plural = len(s.ph_re.findall(m["body"])) > 1 or (m["post"] or "").lower() == "commands"
                head = m.start("pre") if m["pre"] else m.start("body")
                dative = tongue == "de" and (m["contr"] is not None or _word_before(m.string, head) in _DATIVE_PREPOSITIONS)
                phrase = self.phrase(("inline_plural" if plural else "inline") + ("_dative" if dative else ""), tongue)
                if m["contr"]:
                    phrase = f"{_CONTRACTIONS[m['contr'].lower()]} {phrase}"
                return phrase[:1].upper() + phrase[1:] if _opens_sentence(m.string, m.start()) else phrase

            # One pass: an inserted phrase must never be matched as a placeholder again.
            text = _inline_pattern(ph, tongue == "de").sub(phrase_at, text)
        return Utterance(self._shown(s, units), text, tongue, seam)

    def _group_part(self, group: list[_Sentence], seam: bool, units: SpokenUnits, lang: str) -> Utterance:
        tongue = detect_language(speakable(" ".join(s.prose for s in group), units), lang)
        n = sum(len(s.marks) for s in group)
        phrase = self.phrase("sentence" if n == 1 else "sentence_plural", tongue)
        return Utterance(" ".join(self._shown(s, units) for s in group), phrase, tongue, seam)
