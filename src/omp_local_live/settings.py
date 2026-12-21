"""The settings the MCP config tools may change at runtime: allow-list, numeric bounds, and when a change applies.

Bounds are the [proposed] values of the MCP config plan, accepted as defaults. Types, choices, cross-field rules
(neg_threshold <= threshold, early_ms < silence_ms) and the content of the open tables are checked by
config.build_config. Imports nothing from the package, so config.py can use it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    group: str
    apply: str
    numeric: bool = False
    low: float | None = None
    high: float | None = None
    low_open: bool = False
    integer: bool = False
    choices: tuple[str, ...] | None = None

    def describe(self) -> dict:
        if not self.numeric:
            described: dict = {"type": "string"}
        else:
            described = {
                "type": "integer" if self.integer else "number",
                "low": self.low,
                "high": self.high,
                "low_open": self.low_open,
            }
        if self.choices is not None:
            described["choices"] = list(self.choices)
        return described

    def check(self, key: str, value: object) -> None:
        if not self.numeric:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        if self.integer and not isinstance(value, int):
            raise ValueError(f"{key} must be a whole number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        below = self.low is not None and (value <= self.low if self.low_open else value < self.low)
        above = self.high is not None and value > self.high
        if below and self.low_open:
            raise ValueError(f"{key} must be greater than {self.low}")
        if below or above:
            if self.high is None:
                raise ValueError(f"{key} must be at least {self.low}")
            raise ValueError(f"{key} must be between {self.low} and {self.high}")


def _number(group: str, apply: str, low: float, high: float | None = None, **kw: bool) -> Setting:
    return Setting(group, apply, numeric=True, low=low, high=high, **kw)


SETTINGS: dict[str, Setting] = {
    "vad.threshold": _number("vad", "next_window", 0.05, 0.95),
    "vad.neg_threshold": _number("vad", "next_window", 0.05, 0.95),
    "vad.silence_ms": _number("vad", "next_boundary", 300, 10000, integer=True),
    "vad.early_ms": _number("vad", "next_boundary", 0, 10000, integer=True),
    "vad.min_speech_ms": _number("vad", "next_boundary", 50, 2000, integer=True),
    "vad.preroll_ms": _number("vad", "next_window", 0, 1000, integer=True),
    "vad.barge_in_ms": _number("vad", "live", 100, 2000, integer=True),
    "conversation.speed": _number("conversation", "next_answer", 1.0, 2.0),
    "conversation.voice": Setting("conversation", "next_call", choices=("female", "male")),
    "conversation.fallback_language": Setting("conversation", "next_user_turn", choices=("de", "en")),
    "server.ws_connect_timeout": _number("server", "next_call", 0, 300, low_open=True),
    "backend.context": _number("backend", "next_call", 1, 131072, integer=True),
    "backend.slots": _number("backend", "next_call", 1, 8, integer=True),
    "backend.load_timeout": _number("backend", "next_call", 0, 600, low_open=True),
}

# Tables whose keys are free names (triggers, symbols, phrase kinds); their content is checked by config.build_config.
OPEN_TABLES: dict[str, Setting] = {
    "replacements": Setting("replacements", "next_user_turn"),
    "conversation.units": Setting("conversation", "next_answer"),
    "conversation.commands": Setting("command replacement", "next_user_turn"),
}
CAPPED_TABLES = ("replacements", "conversation.units")
MAX_TEXT = 200
MAX_ENTRIES = 200


def lookup(key: str) -> Setting | None:
    """The setting for a dotted key: a scalar, or any key inside an open table. None when the key is not settable."""
    if key in SETTINGS:
        return SETTINGS[key]
    for table, setting in OPEN_TABLES.items():
        if key == table or key.startswith(table + "."):
            return setting
    return None


def check_key(key: str, value: object) -> Setting:
    """Raises ValueError unless `key` is settable and `value` is within its bounds. Returns the setting."""
    setting = lookup(key)
    if setting is None:
        raise ValueError(f"{key} is not a runtime setting; edit config.toml for it")
    if key in OPEN_TABLES and not isinstance(value, dict):
        raise ValueError(f"{key} must be a table")
    if key in CAPPED_TABLES and isinstance(value, dict) and len(value) > MAX_ENTRIES:
        raise ValueError(f"{key} must have at most {MAX_ENTRIES} entries")
    if key not in SETTINGS:
        _check_open(key, value)
    setting.check(key, value)
    return setting


def _check_open(key: str, value: object) -> None:
    _check_text(key, key)
    if isinstance(value, str):
        _check_text(key, value)
    elif isinstance(value, dict):
        for child, child_value in value.items():
            _check_open(f"{key}.{child}", child_value)
    elif isinstance(value, list):
        for item in value:
            _check_open(key, item)


def _check_text(key: str, text: str) -> None:
    if len(text) > MAX_TEXT:
        raise ValueError(f"{key} must be at most {MAX_TEXT} characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in text):
        raise ValueError(f"{key} must not contain control characters")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{key} must be valid unicode text") from None


def check_tables(tables: dict) -> None:
    """Raises ValueError if any key in the overrides tables is not settable or is out of bounds."""
    for key, value in tables.items():
        _check_table_entry(key, value)


def _check_table_entry(key: str, value: object) -> None:
    if lookup(key) is not None:
        check_key(key, value)
        return
    if not isinstance(value, dict):
        raise ValueError(f"{key} is not a runtime setting; edit config.toml for it")
    for child, child_value in value.items():
        _check_table_entry(f"{key}.{child}", child_value)
