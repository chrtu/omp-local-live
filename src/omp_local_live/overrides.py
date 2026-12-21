"""Writes to the persisted MCP overrides (`overrides.toml`): read-modify-write under a lock, atomic replace, audit log.

The lock covers the read, the change, the validation and the write, so MCP processes cannot lose each other's edits.
The replace is atomic, so the config loader sees either the old revision or the new one, never a partial file.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path
from typing import NamedTuple

from .config import (
    OVERRIDES_FILE,
    OVERRIDES_SCHEMA,
    Config,
    ConfigError,
    Overrides,
    build_with,
    layered_data,
    read_overrides,
)
from .settings import OPEN_TABLES, SETTINGS, Setting, check_key, check_tables, lookup

LOCK_FILE = "overrides.lock"
TMP_FILE = "overrides.tmp"
AUDIT_FILE = "overrides.log"
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


class Change(NamedTuple):
    """One value the write changed. `key` is dotted, e.g. "vad.silence_ms" or "replacements.stand up"; None means unset."""

    key: str
    old: object
    new: object


@dataclass(frozen=True)
class Result:
    revision: int
    changes: tuple[Change, ...]


def update(
    directory: Path,
    edit: Callable[[Overrides], tuple[Overrides, list[Change]]],
    *,
    source: str,
    validate: Callable[[Overrides], None],
) -> Result:
    """Applies `edit` to the stored overrides and persists the result as the next revision.

    `edit` returns the new overrides and the changes; no changes leaves the file alone. `validate` gets the candidate
    before anything is written and raises ConfigError to refuse it. A file that does not read is refused too: the
    owner fixes or removes it rather than having it overwritten. `source` names the caller in the audit log.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir(mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)
    fd = os.open(directory / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        stored = read_overrides(directory)
        updated, changes = edit(stored)
        if not changes:
            return Result(stored.revision, ())
        revision = stored.revision + 1
        candidate = replace(updated, revision=revision)
        validate(candidate)
        _write(directory, candidate)
        _audit(directory, revision, source, changes)
        return Result(revision, tuple(changes))
    finally:
        os.close(fd)


def _write(directory: Path, overrides: Overrides) -> None:
    tmp = directory / TMP_FILE
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(_render(overrides))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, directory / OVERRIDES_FILE)
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _audit(directory: Path, revision: int, source: str, changes: list[Change]) -> None:
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "revision": revision,
        "source": source,
        "changes": [{"key": c.key, "old": c.old, "new": c.new} for c in changes],
    }
    fd = os.open(directory / AUDIT_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _render(overrides: Overrides) -> str:
    lines = [
        f"schema = {OVERRIDES_SCHEMA}",
        f"revision = {overrides.revision}",
        f"updated_at = {_value(datetime.now(timezone.utc).isoformat(timespec='seconds'))}",
    ]
    if overrides.remove_replacements:
        lines.append(f"remove_replacements = {_value(list(overrides.remove_replacements))}")
    if overrides.remove_units:
        lines.append(f"remove_units = {_value(list(overrides.remove_units))}")
    _tables(lines, (), overrides.tables)
    return "\n".join(lines) + "\n"


def _tables(lines: list[str], path: tuple[str, ...], table: dict) -> None:
    if path:
        lines.extend(["", "[" + ".".join(_key(part) for part in path) + "]"])
    for key, value in table.items():
        if not isinstance(value, dict):
            lines.append(f"{_key(key)} = {_value(value)}")
    for key, value in table.items():
        if isinstance(value, dict):
            _tables(lines, (*path, key), value)


def _key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else _string(key)


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_value(item) for item in value) + "]"
    raise TypeError(f"cannot store {type(value).__name__} in overrides")


def _string(text: str) -> str:
    # JSON string escapes are valid TOML basic-string escapes; DEL is a control character TOML forbids unescaped.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


_OPEN_PREFIXES = ("replacements", "conversation.units")
_REMOVALS = {"replacements": "remove_replacements", "conversation.units": "remove_units"}


@dataclass(frozen=True)
class Store:
    """The persisted overrides in `directory`, validated against the config at `config_path` with `cli` applied."""

    directory: Path
    config_path: Path | None = None
    cli: dict | None = None

    def set(self, key: str, value: object, *, source: str) -> Result:
        check_key(key, value)

        def edit(stored: Overrides) -> tuple[Overrides, list[Change]]:
            tables = copy.deepcopy(stored.tables)
            old = _get(tables, key)
            lists = _lists(stored)
            lifted = _lift_removals(lists, key, value)
            if old == value and not lifted:
                return stored, []
            _put(tables, key, value)
            return _with_lists(stored, tables, lists), [Change(key, old, value)]

        return update(self.directory, edit, source=source, validate=self._validate)

    def reset(self, key: str, *, source: str) -> Result:
        """Back to the config.toml value: drops the override and any removal of the key."""
        if lookup(key) is None:
            raise ValueError(f"{key} is not a runtime setting; edit config.toml for it")

        def edit(stored: Overrides) -> tuple[Overrides, list[Change]]:
            tables = copy.deepcopy(stored.tables)
            old = _get(tables, key)
            lists = _lists(stored)
            lifted = _lift_removal(lists, key)
            if old is None and not lifted:
                return stored, []
            if old is not None:
                _drop(tables, key)
            return _with_lists(stored, tables, lists), [Change(key, old, None)]

        return update(self.directory, edit, source=source, validate=self._validate)

    def remove(self, key: str, *, source: str) -> Result:
        """Takes a replacement or unit out of the effective config, config.toml entry included."""
        if _removal(key) is None:
            raise ValueError(f"{key} is not a replacement or a unit; reset it instead")
        base = layered_data(self.config_path, cli=self.cli, overrides=Overrides())

        def edit(stored: Overrides) -> tuple[Overrides, list[Change]]:
            tables = copy.deepcopy(stored.tables)
            old = _get(tables, key)
            lists = _lists(stored)
            added = _get(base, key) is not None and _add_removal(lists, key)
            if old is None and not added:
                return stored, []
            if old is not None:
                _drop(tables, key)
            return _with_lists(stored, tables, lists), [Change(key, old, None)]

        return update(self.directory, edit, source=source, validate=self._validate)

    def list_settings(self) -> dict:
        """Every settable value with its source, the removals, and why the file was refused if it was."""
        try:
            stored = read_overrides(self.directory)
            cfg = build_with(self.config_path, cli=self.cli, overrides=stored)
        except ConfigError as e:
            stored = Overrides()
            cfg = build_with(self.config_path, cli=self.cli, overrides=stored)
            return {"revision": None, "overrides_error": str(e), **_listing(stored, cfg)}
        return {"revision": stored.revision, "overrides_error": None, **_listing(stored, cfg)}

    def _validate(self, candidate: Overrides) -> None:
        try:
            check_tables(candidate.tables)
        except ValueError as e:
            raise ConfigError(str(e)) from e
        build_with(self.config_path, cli=self.cli, overrides=candidate)


def _path(key: str) -> tuple[str, ...]:
    # Trigger and symbol names may contain dots, so the open tables split only once.
    for prefix in _OPEN_PREFIXES:
        if key.startswith(prefix + "."):
            return (*prefix.split("."), key[len(prefix) + 1 :])
    return tuple(key.split("."))


def _get(tables: dict, key: str) -> object | None:
    node: object = tables
    for part in _path(key):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _put(tables: dict, key: str, value: object) -> None:
    *parents, leaf = _path(key)
    node = tables
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _drop(tables: dict, key: str) -> None:
    *parents, leaf = _path(key)
    node = tables
    for part in parents:
        node = node[part]
    del node[leaf]


def _removal(key: str) -> tuple[str, str] | None:
    for prefix, field_name in _REMOVALS.items():
        if key.startswith(prefix + "."):
            return field_name, key[len(prefix) + 1 :]
    return None


def _lists(stored: Overrides) -> dict[str, list[str]]:
    return {"remove_replacements": list(stored.remove_replacements), "remove_units": list(stored.remove_units)}


def _with_lists(stored: Overrides, tables: dict, lists: dict[str, list[str]]) -> Overrides:
    return replace(
        stored,
        tables=tables,
        remove_replacements=tuple(lists["remove_replacements"]),
        remove_units=tuple(lists["remove_units"]),
    )


def _lift_removal(lists: dict[str, list[str]], key: str) -> bool:
    removal = _removal(key)
    if removal is None or removal[1] not in lists[removal[0]]:
        return False
    lists[removal[0]].remove(removal[1])
    return True


def _lift_removals(lists: dict[str, list[str]], key: str, value: object) -> bool:
    """Setting a table lifts the removal of each name in it; setting any other key lifts that key's removal."""
    names = [f"{key}.{name}" for name in value] if key in _REMOVALS and isinstance(value, dict) else [key]
    return any([_lift_removal(lists, name) for name in names])


def _add_removal(lists: dict[str, list[str]], key: str) -> bool:
    removal = _removal(key)
    if removal is None or removal[1] in lists[removal[0]]:
        return False
    lists[removal[0]].append(removal[1])
    return True


def _listing(stored: Overrides, cfg: Config) -> dict:
    entries = [_entry(key, reduce(getattr, key.split("."), cfg), stored, setting) for key, setting in SETTINGS.items()]
    replacements, units = OPEN_TABLES["replacements"], OPEN_TABLES["conversation.units"]
    entries += [
        _entry(f"replacements.{trigger}", value, stored, replacements)
        for trigger, value in cfg.replacements.mapping.items()
    ]
    entries += [
        _entry(f"conversation.units.{symbol}", value, stored, units) for symbol, value in cfg.conversation.units.items()
    ]
    entries += [
        _entry(key, value, stored, OPEN_TABLES["conversation.commands"])
        for key, value in _leaves("conversation.commands", cfg.conversation.commands)
    ]
    removed = [f"replacements.{name}" for name in stored.remove_replacements]
    removed += [f"conversation.units.{name}" for name in stored.remove_units]
    return {"settings": entries, "removed": removed}


def _entry(key: str, value: object, stored: Overrides, setting: Setting) -> dict:
    return {
        "key": key,
        "value": value,
        "source": "overrides" if _get(stored.tables, key) is not None else "config",
        "apply": setting.apply,
        "group": setting.group,
    }


def _leaves(prefix: str, table: dict) -> Iterator[tuple[str, object]]:
    for name, value in table.items():
        dotted = f"{prefix}.{name}"
        if isinstance(value, dict):
            yield from _leaves(dotted, value)
        else:
            yield dotted, value
