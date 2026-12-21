from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections.abc import Callable
from decimal import Decimal
from itertools import accumulate
from typing import NamedTuple

_DE = set(
    "und ich ist nicht das die der den dem des ein eine einen einem einer du sie wir ihr es mit auf für von zu "
    "auch noch schon mal bitte danke ja nein doch aber oder wenn dann weil dass wie was wer wo warum gibt geht "
    "habe hast hat sind bin bist war wird werden kann kannst könnte möchte mach mache machen lies lese datei "
    "dateien gut heute mir dir mich dich uns euch sich hier jetzt kurz etwas über im ins am vom zum zur alles klar "
    "erzähl erzähle schau fass zusammen hallo guten morgen tag abend gerne leider natürlich genau okay".split()
)
_EN = set(
    "and i is not the a an you we they it with on for of to also still already please thanks thank yes no but or "
    "if then because that how what who where why there's it's i'm you're can could would should will have has "
    "had are am was were do does did read file files good today me my your us here now short something about in "
    "into at from hello hi morning sure okay right just let tell run tests fix build".split()
)
_WORD = re.compile(r"[a-zA-ZäöüÄÖÜß']+")


def _nfc(text: str) -> str:
    """Composed form at every entry point: a decomposed "ä" is one letter for the word lists and the speech cleanup."""
    return unicodedata.normalize("NFC", text)


def detect_language(text: str, default: str) -> str:
    """'de' or 'en' from function words and umlauts; `default` when the text gives no clear hint."""
    text = _nfc(text)
    words = [w.lower() for w in _WORD.findall(text)]
    de = sum(w in _DE for w in words) + 2 * len(re.findall(r"[äöüÄÖÜß]", text))
    en = sum(w in _EN for w in words)
    if de > en:
        return "de"
    if en > de:
        return "en"
    return default


# omp wraps agent answers for a realtime model that rephrases them (prompts/agent-*.md in omp's live module); the
# bridge reads them out, so the labels and the instructions to the model go.
_AGENT_LABEL = re.compile(r'^\s*"Agent (?:Final Message|Update)":\s*')
_AGENT_UPDATE_NOTE = re.compile(r"^\s*Work you started earlier reported back\..*?(?:\n\s*\n|$)", re.DOTALL)
# Blockquote and list markers may precede a fence, nested ("> - ```"), so a fence in an item or quote is found too.
_CONTAINER = r"(?:\s*(?:>|[-*+]\s|\d{1,9}[.)]\s))*\s*"
_FENCE_OPEN = re.compile(_CONTAINER + r"(`{3,}|~{3,})(.*)")
_FENCE_CLOSE = re.compile(_CONTAINER + r"(`{3,}|~{3,})\s*")


def _without_fences(text: str) -> str:
    """Drops fenced code blocks, ``` or ~~~ as CommonMark has them, at any indent: closed by a fence of the same
    character at least as long. A block left open runs to the end of the text."""
    kept, fence = [], None
    for line in re.split(r"\r\n|\r|\n", text):
        if fence is None:
            m = _FENCE_OPEN.fullmatch(line)
            if m and not (m[1][0] == "`" and "`" in m[2]):
                fence = m[1]
            else:
                kept.append(line)
        else:
            m = _FENCE_CLOSE.fullmatch(line)
            if m and m[1][0] == fence[0] and len(m[1]) >= len(fence):
                fence = None
    return "\n".join(kept)


def agent_text(text: str) -> str:
    """What to read aloud of an agent answer omp sent: without omp's labels and without code blocks."""
    text = _nfc(text)
    text = _AGENT_LABEL.sub("", text)
    text = _AGENT_UPDATE_NOTE.sub("", text)
    return _without_fences(text).strip()


# Units per language: symbol -> (singular, plural). Only a number equal to 1 takes the singular.
_UNITS_EN = {
    "ms": ("millisecond", "milliseconds"), "s": ("second", "seconds"), "min": ("minute", "minutes"),
    "h": ("hour", "hours"), "B": ("byte", "bytes"), "kB": ("kilobyte", "kilobytes"), "KB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"), "GB": ("gigabyte", "gigabytes"), "TB": ("terabyte", "terabytes"),
    "KiB": ("kibibyte", "kibibytes"), "MiB": ("mebibyte", "mebibytes"), "GiB": ("gibibyte", "gibibytes"),
    "MB/s": ("megabyte per second", "megabytes per second"), "GB/s": ("gigabyte per second", "gigabytes per second"),
    "kbit/s": ("kilobit per second", "kilobits per second"), "Mbit/s": ("megabit per second", "megabits per second"),
    "Gbit/s": ("gigabit per second", "gigabits per second"),
    "Hz": ("hertz", "hertz"), "kHz": ("kilohertz", "kilohertz"), "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"),
    "mm": ("millimeter", "millimeters"), "cm": ("centimeter", "centimeters"), "m": ("meter", "meters"),
    "km": ("kilometer", "kilometers"), "mg": ("milligram", "milligrams"), "g": ("gram", "grams"),
    "kg": ("kilogram", "kilograms"), "ml": ("milliliter", "milliliters"), "l": ("liter", "liters"),
    "W": ("watt", "watts"), "kW": ("kilowatt", "kilowatts"), "V": ("volt", "volts"),
    "mA": ("milliampere", "milliamperes"), "Wh": ("watt hour", "watt hours"), "kWh": ("kilowatt hour", "kilowatt hours"),
    "px": ("pixel", "pixels"), "fps": ("frame per second", "frames per second"),
    "km/h": ("kilometer per hour", "kilometers per hour"), "m/s": ("meter per second", "meters per second"),
    "°C": ("degree Celsius", "degrees Celsius"), "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "°": ("degree", "degrees"),
}
_UNITS_DE = {
    "ms": ("Millisekunde", "Millisekunden"), "s": ("Sekunde", "Sekunden"), "min": ("Minute", "Minuten"),
    "h": ("Stunde", "Stunden"), "B": ("Byte", "Byte"), "kB": ("Kilobyte", "Kilobyte"), "KB": ("Kilobyte", "Kilobyte"),
    "MB": ("Megabyte", "Megabyte"), "GB": ("Gigabyte", "Gigabyte"), "TB": ("Terabyte", "Terabyte"),
    "KiB": ("Kibibyte", "Kibibyte"), "MiB": ("Mebibyte", "Mebibyte"), "GiB": ("Gibibyte", "Gibibyte"),
    "MB/s": ("Megabyte pro Sekunde",) * 2, "GB/s": ("Gigabyte pro Sekunde",) * 2,
    "kbit/s": ("Kilobit pro Sekunde",) * 2, "Mbit/s": ("Megabit pro Sekunde",) * 2,
    "Gbit/s": ("Gigabit pro Sekunde",) * 2,
    "Hz": ("Hertz",) * 2, "kHz": ("Kilohertz",) * 2, "MHz": ("Megahertz",) * 2, "GHz": ("Gigahertz",) * 2,
    "mm": ("Millimeter",) * 2, "cm": ("Zentimeter",) * 2, "m": ("Meter",) * 2, "km": ("Kilometer",) * 2,
    "mg": ("Milligramm",) * 2, "g": ("Gramm",) * 2, "kg": ("Kilogramm",) * 2,
    "ml": ("Milliliter",) * 2, "l": ("Liter",) * 2,
    "W": ("Watt",) * 2, "kW": ("Kilowatt",) * 2, "V": ("Volt",) * 2, "mA": ("Milliampere",) * 2,
    "Wh": ("Wattstunde", "Wattstunden"), "kWh": ("Kilowattstunde", "Kilowattstunden"),
    "px": ("Pixel",) * 2, "fps": ("Bild pro Sekunde", "Bilder pro Sekunde"),
    "km/h": ("Kilometer pro Stunde",) * 2, "m/s": ("Meter pro Sekunde",) * 2,
    "°C": ("Grad Celsius",) * 2, "°F": ("Grad Fahrenheit",) * 2, "°": ("Grad",) * 2,
}
# A URL ends before sentence punctuation, markup and an unbalanced bracket, so an autolink's ">" stays out of it, while
# "[::1]" and "a_(b)" stay whole.
_URL = (
    r"(?:https?://|www\.)(?:[^\s<>()\[\]`]|\([^\s<>()]*\)|\[[^\s<>\[\]]*\])*"
    r"(?:[^\s<>()\[\].,;:!?'\"*_`]|\([^\s<>()]*\)|\[[^\s<>\[\]]*\])"
)
# URLs, "v3.12" and three-part numbers ("1.2.3") are matched first and emitted as written. A URL ends before
# sentence punctuation, so a splitter boundary after it survives.
_PROTECTED = (
    rf"(?P<skip>{_URL}|(?<!\w)v\d+(?:\.\d+)+(?![\w]|\.\w)"
    r"|(?<![\w.,/])\d+(?:\.\d+){2,}(?![\w]|\.\w))"
)
# A number (not inside an identifier, scientific notation or thousands group), a space at most, a unit;
# no word, "/" or caret after it.
_NUMBER_UNIT = _PROTECTED + "|" + (
    r"(?<![\w.,/])(?<!\d[eE][+-])(?P<num>\d+(?:[.,]\d+)?|\.\d+)(?P<gap>[ \u00a0\u202f]?)(?P<unit>{units})(?![\w/^])"
)
_THOUSANDS = re.compile(r"\d{1,3}[.,]\d{3}")
_DECIMAL_WORD = {"en": "point", "de": "Komma"}
# Between digits, with no letter, digit, separator or "/" glued on the outside: identifiers and paths keep their
# separator. A period after the number may end the sentence.
_DECIMAL = re.compile(r"(?<![\w./,])(?P<int>\d+)[.,](?P<frac>\d+)(?!\w|[.,]\w)")
_NUMBER_DECIMAL = re.compile(r"(?P<int>\d*)[.,](?P<frac>\d+)")


def _spell_decimal(int_part: str, frac: str, word: str) -> str:
    return " ".join(p for p in (int_part, word, frac) if p)


def _spell_number(num: str, word: str) -> str:
    m = _NUMBER_DECIMAL.fullmatch(num)
    return _spell_decimal(m["int"], m["frac"], word) if m else num


def _spell_decimals(text: str, word: str) -> str:
    def said(m: re.Match) -> str:
        if _THOUSANDS.fullmatch(m[0]):
            return m[0]
        return _spell_decimal(m["int"], m["frac"], word)

    return _DECIMAL.sub(said, text)


def _say(m: re.Match, table: dict[str, tuple[str, str]], word: str) -> str | None:
    if m["skip"]:
        return m[0]
    num, gap, symbol = m["num"], m["gap"], m["unit"]
    # A single letter after a space is usually a word ("Schritt 3 s"), so only "5s" counts as a unit.
    # Not spoken as a unit: None leaves the text as it is.
    if _THOUSANDS.fullmatch(num) or (gap and len(symbol) == 1 and symbol.isalpha()):
        return None
    singular, plural = table[symbol]
    # Decimal, so "1,0" and "1.0" are one too.
    return f"{_spell_number(num, word)} {singular if Decimal(num.replace(',', '.')) == 1 else plural}"


class SpokenUnits:
    """Spells out units after numbers for the speech model. `custom` maps a symbol to words, or to a
    {singular, plural} table, for both languages and overrides the built-in units."""

    def __init__(self, custom: dict[str, str | dict[str, str]]):
        extra = {
            _nfc(s): (w, w) if isinstance(w, str) else (w["singular"], w["plural"]) for s, w in custom.items()
        }
        self._tables = {lang: {**table, **extra} for lang, table in (("en", _UNITS_EN), ("de", _UNITS_DE))}
        alternatives = "|".join(re.escape(s) for s in sorted({*_UNITS_EN, *extra}, key=len, reverse=True))
        self._pattern = re.compile(_NUMBER_UNIT.replace("{units}", alternatives))

    def keep(self, text: str) -> str:
        """The text as shown: recognized units stay as written."""
        return _render(text, self._pattern, lambda m: m[0], _tidy)

    def spell(self, text: str, lang: str) -> str:
        table, word = self._tables[lang], _DECIMAL_WORD[lang]
        return _render(text, self._pattern, lambda m: _say(m, table, word), lambda s: _spell_decimals(_tidy(s), word))

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Where the recognized units are in `text`."""
        return [m.span() for m in self._pattern.finditer(text)]

    def words(self) -> str:
        """Every word `spell` can speak, so a placeholder stem can avoid them."""
        spoken = {w for table in self._tables.values() for pair in table.values() for w in pair}
        return " ".join(spoken | set(_DECIMAL_WORD.values()))


# A marker is followed by horizontal space (a no-break one too) or a line break; the space itself never crosses one.
_H = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_MARKDOWN = re.compile(
    rf"(?P<url>{_URL})|\*\*|__|`+|^#+{_H}*|^{_H}*[-*+](?:{_H}+|(?=\n))|^{_H}*\d+\.(?:{_H}+|(?=\n))",
    re.MULTILINE,
)
_NON_SPEECH = re.compile(r"[^\w\s.,;:!?'\"()\-–—/%€$&+@äöüÄÖÜß]", re.UNICODE)


def _tidy(text: str) -> str:
    return re.sub(r"\s+", " ", _NON_SPEECH.sub("", text))


def _render(text: str, pattern: re.Pattern, said: Callable[[re.Match], str | None], tidy: Callable[[str], str]) -> str:
    """Cleans the text between recognized units with `tidy`; what a unit becomes is not cleaned. `said` returning None
    leaves the unit in the text to be cleaned like the rest."""
    out, last = [], 0
    for m in pattern.finditer(text):
        words = said(m)
        if words is None:
            continue
        out.append(tidy(text[last:m.start()]))
        out.append(words)
        last = m.end()
    out.append(tidy(text[last:]))
    return "".join(out).strip()


def _strip_markdown(text: str) -> str:
    """Drops markdown markers, except inside a URL, which stays as written."""
    return _MARKDOWN.sub(lambda m: "" if m["url"] is None else m[0], text)


def speakable(text: str, units: SpokenUnits) -> str:
    """What the transcript shows: markdown and symbols that should not be read aloud are stripped; units stay."""
    return units.keep(_strip_markdown(_nfc(text)))


def spoken(text: str, lang: str, units: SpokenUnits) -> str:
    """What the speech model reads: `speakable` with units after numbers spelled out in `lang`."""
    return units.spell(_strip_markdown(_nfc(text)), lang)


# Four MAX_MESSAGE_BYTES (D8). A TTS request never exceeds it, so text without punctuation cannot grow one request
# without bound.
MAX_SPEECH_CHARS = 4 * 4096
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|(?<=[:;])\s+|\n+")
_DIGIT_RUN = re.compile(r"\d+(?:[.,]\d+)*")


def _unsplittable(text: str, units: SpokenUnits) -> list[tuple[int, int]]:
    """Spans a cut must not land inside: recognized units, numbers with decimals, and a base with its combining marks."""
    marks = [(i - 1, i + 1) for i, c in enumerate(text) if unicodedata.category(c).startswith("M")]
    return units.spans(text) + [m.span() for m in _DIGIT_RUN.finditer(text)] + marks


def _hard_cut(text: str, cut: int, nxt: int) -> bool:
    """Whether a cut splits a word or number: no whitespace on either side, so its pieces join without a space."""
    return cut == nxt and not text[cut - 1].isspace() and not text[cut].isspace()


def _inside_of(spans: list[tuple[int, int]]) -> Callable[[int], bool]:
    """Whether a cut at x would land inside one of `spans`; a cut at a span's start or end is fine."""
    spans = sorted(spans)
    starts = [s for s, _ in spans]
    reach = list(accumulate((e for _, e in spans), max))

    def inside(x: int) -> bool:
        k = bisect_left(starts, x)
        return k > 0 and reach[k - 1] > x

    return inside


def _cut_point(text: str, lo: int, end: int, inside: Callable[[int], bool]) -> tuple[int, int]:
    """Where to cut `text[lo:end]` so a piece ends by `end`: after the last whitespace before it (the cut and the start
    of the next piece), else at `end` itself, or the last cut outside a span. A span longer than the cap is cut at the
    cap."""
    for i in range(end - 1, lo, -1):
        if text[i].isspace() and not inside(i):
            return i, i + 1
    for q in range(end, lo, -1):
        if not inside(q):
            return q, q
    return end, end


def _speech_of(text: str, lang: str, units: SpokenUnits) -> tuple[str, str]:
    """What the transcript shows of `text` and what the speech model reads of it."""
    shown = speakable(text, units)
    return shown, spoken(text, detect_language(shown, lang), units)


def _fit_speech(
    text: str,
    lang: str,
    units: SpokenUnits,
    protect: Callable[[str], list[tuple[int, int]]] | None = None,
    measure: Callable[[str], int] | None = None,
) -> list[tuple[str, bool]]:
    """Cuts `text` so each piece's speech fits `MAX_SPEECH_CHARS`: units and decimals are spelled out, so the speech
    can be longer than the text the splitter capped. `protect` adds spans a cut must not land inside; `measure` gives
    a piece's speech length as the speaker renders it, defaulting to the plain text. Each piece comes with whether it
    joins the one before without a space."""

    def budget(piece: str) -> int:
        return measure(piece) if measure else len(_speech_of(piece, lang, units)[1])

    out, rest, seam = [], text, False
    while rest:
        speech = budget(rest)
        if speech <= MAX_SPEECH_CHARS:
            out.append((rest, seam))
            break
        inside = _inside_of(_unsplittable(rest, units) + (protect(rest) if protect else []))
        end = min(len(rest) - 1, max(1, len(rest) * MAX_SPEECH_CHARS // speech))
        while True:
            cut, nxt = _cut_point(rest, 0, end, inside)
            head = rest[:cut]
            head_speech = budget(head)
            if head_speech <= MAX_SPEECH_CHARS or cut <= 1:
                break
            end = min(cut - 1, max(1, cut * MAX_SPEECH_CHARS // head_speech))
        out.append((head.strip(), seam))
        seam = _hard_cut(rest, cut, nxt)
        rest = rest[nxt:].strip()
    return out


class Utterance(NamedTuple):
    shown: str  # the transcript text of this piece
    speech: str  # what the speech model reads, within `MAX_SPEECH_CHARS`
    lang: str
    seam: bool  # joins the previous utterance without a space: a hard cut split a word


def speech_chunks(
    pieces: list[str],
    seams: list[bool],
    lang: str,
    units: SpokenUnits,
    protect: Callable[[str], list[tuple[int, int]]] | None = None,
    measure: Callable[[str], int] | None = None,
) -> list[tuple[str, bool]]:
    """Each piece of an answer cut to fit the speech cap, as (text, joins the one before without a space); pieces with
    nothing to show are dropped. `seams` holds, per piece, whether it joins the one before without a space."""
    out: list[tuple[str, bool]] = []
    join: bool | None = None  # whether everything since the last kept chunk joins it; None before any
    for piece, piece_seam in zip(pieces, seams):
        for k, (text, inner) in enumerate(_fit_speech(piece, lang, units, protect, measure)):
            flag = inner if k else piece_seam
            join = flag if join is None else join and flag
            if not speakable(text, units):
                continue
            out.append((text, bool(out) and join))
            join = None
    return out


def speech_plan(pieces: list[str], seams: list[bool], lang: str, units: SpokenUnits) -> list[Utterance]:
    """What each piece of an answer shows and speaks, in the piece's own language."""
    out: list[Utterance] = []
    for text, seam in speech_chunks(pieces, seams, lang, units):
        shown = speakable(text, units)
        sentence_lang = detect_language(shown, lang)
        out.append(Utterance(shown, spoken(text, sentence_lang, units), sentence_lang, seam))
    return out


def join_shown(utterances: list[Utterance]) -> str:
    """The transcript of utterances: a space between them, except where a hard cut split a word."""
    parts: list[str] = []
    for utt in utterances:
        if parts and not utt.seam:
            parts.append(" ")
        parts.append(utt.shown)
    return "".join(parts)


class SentenceSplitter:
    """Cuts streamed text into sentences for TTS; a long run without a sentence end is cut at a comma, and any piece
    longer than `MAX_SPEECH_CHARS` at the last space or newline before that. Never cuts inside a recognized unit,
    so a symbol like "fl. oz" stays whole.

    Protection is computed per feed over the pending buffer. Callers feed the whole answer in one call
    (`Conversation._speak`); feeding small chunks re-scans the pending text on every feed, O(pending) each time."""

    def __init__(self, units: SpokenUnits, soft_limit: int = 160, protect: Callable[[str, bool], list[tuple[int, int]]] | None = None):
        self.buf = ""
        self.units = units
        self.soft_limit = soft_limit
        self.protect = protect
        self.seams: list[bool] = []  # per returned piece: joins the one before without a space
        self._seam = False  # whether the pending text joins the last piece without a space

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        return self._emit(self._cut(final=False))

    def _emit(self, pieces: list[tuple[str, bool]]) -> list[str]:
        self.seams.extend(seam for _, seam in pieces)
        return [piece for piece, _ in pieces]

    def _cut(self, final: bool) -> list[tuple[str, bool]]:
        buf = self.buf
        # Spans are computed once over the pending text, and only when a boundary needs them: protection can
        # start in an earlier token than the boundary, so it cannot be resumed from a token start.
        cache: list[Callable[[int], bool]] = []

        def inside(x: int) -> bool:
            if not cache:
                found = _unsplittable(buf, self.units)
                if self.protect is not None:
                    found += self.protect(buf, final)
                cache.append(_inside_of(found))
            return cache[0](x)

        # The first sentence end outside a span, kept while the cut stays before it: a far one is not searched again
        # by every comma cut.
        end_cache: list[re.Match | None] = []

        def next_end(base: int) -> re.Match | None:
            if end_cache and (end_cache[0] is None or end_cache[0].start() >= base):
                return end_cache[0]
            m = _SENTENCE_END.search(buf, base)
            while m and inside(m.start()):
                m = _SENTENCE_END.search(buf, m.start() + 1)
            end_cache[:] = [m]
            return m

        out: list[tuple[str, bool]] = []
        seam = self._seam
        base = 0
        while True:
            m = next_end(base)
            if m and base < m.start() and m.start() - base <= MAX_SPEECH_CHARS:
                out.append((buf[base: m.start()].strip(), seam))
                seam = False
                base = m.end()
                continue
            if len(buf) - base > self.soft_limit:
                # A negative limit counts back from the end of the pending text, as it does in main.
                room = self.soft_limit if self.soft_limit >= 0 else len(buf) - base + self.soft_limit
                cut = buf.rfind(", ", base, base + min(max(room, 0), MAX_SPEECH_CHARS))
                if cut - base > 20 and not inside(cut + 1):
                    out.append((buf[base: cut + 1].strip(), seam))
                    seam = False
                    base = cut + 2
                    continue
            if len(buf) - base > MAX_SPEECH_CHARS:
                start = base
                cut, base = _cut_point(buf, start, start + MAX_SPEECH_CHARS, inside)
                out.append((buf[start:cut].strip(), seam))
                seam = _hard_cut(buf, cut, base)
                continue
            break
        self.buf = buf[base:]
        self._seam = seam
        return [(s, f) for s, f in out if s]

    def flush(self) -> list[str]:
        # Without protection the last feed already cut everything it could; only protection changes at the final cut.
        out = self._cut(final=True) if self.protect is not None else []
        rest = self.buf.strip()
        self.buf = ""
        return self._emit(out + ([(rest, self._seam)] if rest else []))
