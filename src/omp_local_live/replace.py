"""Spoken triggers that expand into longer text, applied to what the user said before it reaches omp."""

from __future__ import annotations

import logging
import re
import sys
import unicodedata
from collections.abc import Mapping

log = logging.getLogger(__name__)


def _phrase(text: str) -> str:
    return " ".join(text.split())


def _body(phrase: str) -> str:
    """Regex for a trigger: a run of whitespace inside it matches any run of whitespace."""
    return r"\s+".join(map(re.escape, phrase.split()))


def _matches_phrase(trigger: str, text: str) -> bool:
    """Whether the matcher takes `text` for `trigger`: re's case-insensitive rules, i.e. simple case folding, so "i"
    matches "I", "İ" and "ı", while "ß" does not match "ss"."""
    return re.fullmatch(_body(trigger), text, re.IGNORECASE) is not None


def _combining_marks() -> str:
    """Character-class body for every combining mark (Unicode category M), as ranges."""
    spans: list[list[int]] = []
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code))[0] == "M":
            if spans and spans[-1][1] == code - 1:
                spans[-1][1] = code
            else:
                spans.append([code, code])
    return "".join(re.escape(chr(lo)) if lo == hi else f"{re.escape(chr(lo))}-{re.escape(chr(hi))}" for lo, hi in spans)


# `\w` leaves combining marks out; a mark belongs to the letter it sits on, so "cafe" + U+0301 is not the word "cafe".
_WORD_CHAR = r"[\w" + _combining_marks() + "]"


class Replacements:
    """Trigger word or phrase -> expansion, matched case-insensitively as whole words; compiled once per config."""

    def __init__(self, mapping: Mapping[str, object]):
        entries: list[tuple[str, str]] = []
        for trigger, expansion in mapping.items():
            if not isinstance(trigger, str) or not _phrase(trigger):
                raise ValueError("replacements: trigger must be a non-empty string")
            if not isinstance(expansion, str) or not expansion.strip():
                raise ValueError(f"replacements.{trigger}: expansion must be a non-empty string")
            phrase = _phrase(trigger)
            for other, _ in entries:
                if _matches_phrase(phrase, other) or _matches_phrase(other, phrase):
                    raise ValueError(f"replacements: duplicate trigger {trigger!r} (matches {other!r} case-insensitively)")
            entries.append((phrase, expansion))

        # Longest first, so "good morning team" wins over "good morning" at the same position.
        ordered = sorted(entries, key=lambda entry: len(entry[0]), reverse=True)
        self.mapping = dict(mapping)
        self.expansions = [expansion for _, expansion in ordered]
        self.pattern = None
        if ordered:
            # Each trigger is its own group, so the matched group's index picks the expansion.
            alternatives = "|".join("(" + _body(trigger) + ")" for trigger, _ in ordered)
            self.pattern = re.compile(rf"(?<!{_WORD_CHAR})(?:{alternatives})(?!{_WORD_CHAR})", re.IGNORECASE | re.UNICODE)

    def apply(self, text: str) -> str:
        """Replaces each trigger in `text` once; inserted expansions are not scanned again."""
        if self.pattern is None:
            return text

        def expand(m: re.Match[str]) -> str:
            log.info("replacement fired for %r", m.group(0))
            return self.expansions[m.lastindex - 1]

        return self.pattern.sub(expand, text)
