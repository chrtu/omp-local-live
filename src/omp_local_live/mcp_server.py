"""MCP server through which omp changes the bridge's runtime settings.

omp runs it as a stdio subprocess (`omp-local-live mcp`). This is the only module that imports `mcp`, so the bridge runs
without the extra. Changes persist to overrides.toml through `Store`; the bridge applies each one where its setting says.
The tools reach only the allow-list in settings.py: no secret, binary, path or port.
"""

from __future__ import annotations

import asyncio
import collections
import json
import signal
import time
from collections.abc import Awaitable, Callable
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

import jsonschema
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
    ToolAnnotations,
)

from .commands import DEFAULT_PHRASES
from .config import _COMMAND_KINDS, _COMMAND_LANGS, layered_data, state_dir
from .overrides import Result, Store
from .settings import MAX_ENTRIES, MAX_TEXT, SETTINGS, lookup
from .status import read_status

WRITE_LIMIT = 30
WRITE_WINDOW_S = 60.0
ACK_TIMEOUT_S = 3.0
ACK_POLL_S = 0.1
LIVE_KEYS = ("revision", "applied_at", "active_call", "last_error", "overrides_error")
_SCALAR = (str, int, float, bool, type(None))
EFFECTIVE_FROM = {
    "live": "immediately",
    "next_window": "next audio window",
    "next_boundary": "next utterance",
    "next_answer": "next answer",
    "next_user_turn": "next user turn",
    "next_call": "next call",
}
INSTRUCTIONS = (
    "Changes omp-local-live's runtime settings: the allow-listed settings, replacements, units and command speech. "
    "Replacements rewrite the user's words before the agent receives them; units and command phrases change only what "
    "is read aloud. "
    "Changes persist to overrides.toml and take effect where each setting says; settings_get shows when. "
    "Secrets, binaries, paths and ports are not reachable."
)


def _obj(properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


_TEXT = {"type": "string", "minLength": 1, "maxLength": MAX_TEXT}
_PHRASES = {"type": "array", "items": _TEXT, "minItems": 1, "maxItems": MAX_ENTRIES}
_LANGUAGE = {"type": "string", "enum": list(_COMMAND_LANGS)}
_KIND = {"type": "string", "enum": list(_COMMAND_KINDS)}
_SETTING_KEY = {"type": "string", "enum": sorted(SETTINGS)}
_SECTION = {"type": "string", "enum": ["all", "vad", "conversation", "server", "backend"]}
_SETTING_VALUE = {"type": ["number", "string"], "maxLength": MAX_TEXT}


class _Tool(NamedTuple):
    name: str
    description: str
    schema: dict
    write: bool
    run: Callable[[dict, str], Awaitable[dict]]


class _RateLimit:
    """At most WRITE_LIMIT accepted write calls in any rolling WRITE_WINDOW_S. Event-loop only, so no lock."""

    def __init__(self) -> None:
        self._stamps: collections.deque[float] = collections.deque()

    def take(self) -> float | None:
        """The slot's timestamp, or None when the window is full."""
        now = time.monotonic()
        while self._stamps and now - self._stamps[0] >= WRITE_WINDOW_S:
            self._stamps.popleft()
        if len(self._stamps) >= WRITE_LIMIT:
            return None
        self._stamps.append(now)
        return now

    def refund(self, stamp: float) -> None:
        if stamp in self._stamps:
            self._stamps.remove(stamp)


def _in_file(base: dict, key: str) -> bool:
    node: object = base
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _source(entry: dict, base: dict) -> str:
    if entry["source"] == "overrides":
        return "override"
    if entry["key"] in SETTINGS and not _in_file(base, entry["key"]):
        return "default"
    return "config.toml"


def _effective(store: Store, key: str, default: object = None) -> object:
    value = next((entry["value"] for entry in store.list_settings()["settings"] if entry["key"] == key), None)
    return default if value is None else value


def _change(store: Store, key: str, write: Callable[[], Result], default: object) -> tuple[object, object, Result]:
    old = _effective(store, key, default)
    result = write()
    return old, _effective(store, key, default), result


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


class _Tools:
    def __init__(self, config_path: Path | None) -> None:
        self.config_path = config_path
        self.state = state_dir()
        self.store = Store(self.state, config_path=config_path)
        self._limit = _RateLimit()
        self._change_lock = asyncio.Lock()
        self.tools = (
            _Tool(
                "settings_get",
                "Read the runtime settings: effective value, source, when a change applies, and the live bridge state.",
                _obj({"section": _SECTION, "key": _SETTING_KEY}),
                False,
                self._settings_get,
            ),
            _Tool(
                "settings_set",
                "Set one runtime setting. Bounds are enforced; the result says whether the bridge has applied it.",
                _obj({"key": _SETTING_KEY, "value": _SETTING_VALUE}, ("key", "value")),
                True,
                self._settings_set,
            ),
            _Tool(
                "settings_reset",
                "Drop the override of one runtime setting so config.toml applies again.",
                _obj({"key": _SETTING_KEY}, ("key",)),
                True,
                self._settings_reset,
            ),
            _Tool(
                "replacements_list",
                "List the replacements applied to the user's words, with their source.",
                _obj({}),
                False,
                self._replacements_list,
            ),
            _Tool(
                "replacements_set",
                "Rewrite the user's words: wherever the user says trigger, the agent receives expansion instead, as if "
                "the user had said it, in this and every later session until it is removed. It does not change how "
                "answers are spoken. Use it only when the user asks for it.",
                _obj({"trigger": _TEXT, "expansion": _TEXT}, ("trigger", "expansion")),
                True,
                self._replacements_set,
            ),
            _Tool(
                "replacements_remove",
                "Remove a replacement, including one from config.toml.",
                _obj({"trigger": _TEXT}, ("trigger",)),
                True,
                self._replacements_remove,
            ),
            _Tool("units_list", "List the spoken unit names in effect, with their source.", _obj({}), False, self._units_list),
            _Tool(
                "units_set",
                "Add or change a unit: after a number, symbol is read aloud as spoken.",
                _obj({"symbol": _TEXT, "spoken": _TEXT}, ("symbol", "spoken")),
                True,
                self._units_set,
            ),
            _Tool(
                "units_remove",
                "Remove a unit, including one from config.toml.",
                _obj({"symbol": _TEXT}, ("symbol",)),
                True,
                self._units_remove,
            ),
            _Tool(
                "command_replacement_list",
                "Show whether command speech is enabled and the phrases per language and kind; built-in phrases fill "
                "every kind not set.",
                _obj({}),
                False,
                self._command_list,
            ),
            _Tool(
                "command_replacement_set_enabled",
                "Turn command speech on or off.",
                _obj({"enabled": {"type": "boolean"}}, ("enabled",)),
                True,
                self._command_set_enabled,
            ),
            _Tool(
                "command_replacement_set_phrases",
                "Replace the phrase list of one language and kind.",
                _obj({"language": _LANGUAGE, "kind": _KIND, "phrases": _PHRASES}, ("language", "kind", "phrases")),
                True,
                self._command_set_phrases,
            ),
            _Tool(
                "command_replacement_remove_phrases",
                "Drop the override of one language and kind so config.toml, or the built-in phrases, apply again.",
                _obj({"language": _LANGUAGE, "kind": _KIND}, ("language", "kind")),
                True,
                self._command_remove_phrases,
            ),
            _Tool(
                "status",
                "Show the overrides revision, any refused overrides file, and the bridge's last status report.",
                _obj({}),
                False,
                self._status,
            ),
        )
        self._by_name = {tool.name: tool for tool in self.tools}

    async def call(self, name: str, args: dict) -> CallToolResult:
        tool = self._by_name.get(name)
        if tool is None:
            return _result(f"unknown tool {name}", is_error=True)
        try:
            try:
                jsonschema.validate(args, tool.schema)
            except jsonschema.ValidationError as e:
                where = "/".join(map(str, e.absolute_path)) or "arguments"
                raise ValueError(f"invalid arguments at {where}: fails {e.validator}") from e
            payload = await tool.run(args, f"mcp:{name}")
        except (ValueError, OSError) as e:
            return _result(str(e), is_error=True)
        return _result(json.dumps(payload, ensure_ascii=False, indent=2))

    def _header(self, listing: dict) -> dict:
        return {
            "revision": listing["revision"],
            "overrides_error": listing["overrides_error"],
        }

    async def _live(self) -> dict:
        status = await asyncio.to_thread(read_status, self.state) or {}
        live = {key: status.get(key) for key in LIVE_KEYS}
        return {key: value if isinstance(value, _SCALAR) else None for key, value in live.items()}

    async def _settle(self, revision: int) -> str:
        """`applied` once the bridge reports the revision; `persisted_pending` if not within ACK_TIMEOUT_S."""
        deadline = time.monotonic() + ACK_TIMEOUT_S
        while True:
            status = await asyncio.to_thread(read_status, self.state) or {}
            applied = status.get("revision")
            stored = (await asyncio.to_thread(self.store.list_settings))["revision"]
            failed = status.get("last_error") or status.get("overrides_error")
            if isinstance(applied, int) and stored is not None and revision <= applied <= stored and not failed:
                return "applied"
            if time.monotonic() >= deadline:
                return "persisted_pending"
            await asyncio.sleep(ACK_POLL_S)

    async def _write(self, key: str, write: Callable[[], Result], default: object = None) -> dict:
        stamp = self._limit.take()
        if stamp is None:
            raise ValueError(
                f"rate_limited: at most {WRITE_LIMIT} changes per {int(WRITE_WINDOW_S)} seconds; try again later"
            )
        async with self._change_lock:
            try:
                old, new, result = await asyncio.to_thread(_change, self.store, key, write, default)
            except (ValueError, OSError):
                self._limit.refund(stamp)
                raise
        apply = lookup(key).apply
        if not result.changes:
            self._limit.refund(stamp)
            outcome, effective_from = "unchanged", None
        else:
            outcome = await self._settle(result.revision)
            effective_from = EFFECTIVE_FROM[apply]
        return {
            "key": key,
            "old": old,
            "new": new,
            "revision": result.revision,
            "apply": apply,
            "result": outcome,
            "effective_from": effective_from,
        }

    async def _listing(self) -> tuple[dict, dict]:
        listing = await asyncio.to_thread(self.store.list_settings)
        base = await asyncio.to_thread(layered_data, self.config_path)
        return listing, base

    async def _table(self, prefix: str, name_label: str, value_label: str) -> dict:
        listing, base = await self._listing()
        entries = [
            {name_label: entry["key"][len(prefix) :], value_label: entry["value"], "source": _source(entry, base)}
            for entry in listing["settings"]
            if entry["key"].startswith(prefix)
        ]
        return {**self._header(listing), "entries": entries}

    async def _settings_get(self, args: dict, source: str) -> dict:
        listing, base = await self._listing()
        key, section = args.get("key"), args.get("section", "all")
        settings = [
            {
                "key": entry["key"],
                "value": entry["value"],
                "source": _source(entry, base),
                "apply": entry["apply"],
                **SETTINGS[entry["key"]].describe(),
            }
            for entry in listing["settings"]
            if entry["key"] in SETTINGS
            and (key is None or entry["key"] == key)
            and (section == "all" or entry["key"].split(".")[0] == section)
        ]
        return {**self._header(listing), "settings": settings, "live": await self._live()}

    async def _settings_set(self, args: dict, source: str) -> dict:
        key, value = args["key"], args["value"]
        return await self._write(key, lambda: self.store.set(key, value, source=source))

    async def _settings_reset(self, args: dict, source: str) -> dict:
        key = args["key"]
        return await self._write(key, lambda: self.store.reset(key, source=source))

    async def _replacements_list(self, args: dict, source: str) -> dict:
        return await self._table("replacements.", "trigger", "expansion")

    async def _replacements_set(self, args: dict, source: str) -> dict:
        key = f"replacements.{args['trigger']}"
        return await self._write(key, lambda: self.store.set(key, args["expansion"], source=source))

    async def _replacements_remove(self, args: dict, source: str) -> dict:
        key = f"replacements.{args['trigger']}"
        return await self._write(key, lambda: self.store.remove(key, source=source))

    async def _units_list(self, args: dict, source: str) -> dict:
        return await self._table("conversation.units.", "symbol", "spoken")

    async def _units_set(self, args: dict, source: str) -> dict:
        key = f"conversation.units.{args['symbol']}"
        return await self._write(key, lambda: self.store.set(key, args["spoken"], source=source))

    async def _units_remove(self, args: dict, source: str) -> dict:
        key = f"conversation.units.{args['symbol']}"
        return await self._write(key, lambda: self.store.remove(key, source=source))

    async def _command_list(self, args: dict, source: str) -> dict:
        listing, base = await self._listing()
        prefix = "conversation.commands."
        configured: dict[str, dict[str, list[str]]] = {}
        enabled = True  # built-in default, see commands.CommandSpeech
        for entry in listing["settings"]:
            if entry["key"] == prefix + "enabled":
                enabled = entry["value"]
            elif entry["key"].startswith(prefix):
                lang, kind = entry["key"][len(prefix) :].split(".")
                configured.setdefault(lang, {})[kind] = entry["value"]
        phrases = {lang: {**table, **configured.get(lang, {})} for lang, table in DEFAULT_PHRASES.items()}
        return {**self._header(listing), "enabled": enabled, "phrases": phrases}

    async def _command_set_enabled(self, args: dict, source: str) -> dict:
        key = "conversation.commands.enabled"
        return await self._write(key, lambda: self.store.set(key, args["enabled"], source=source))

    async def _command_set_phrases(self, args: dict, source: str) -> dict:
        key = f"conversation.commands.{args['language']}.{args['kind']}"
        default = DEFAULT_PHRASES[args["language"]].get(args["kind"])
        return await self._write(key, lambda: self.store.set(key, args["phrases"], source=source), default)

    async def _command_remove_phrases(self, args: dict, source: str) -> dict:
        key = f"conversation.commands.{args['language']}.{args['kind']}"
        default = DEFAULT_PHRASES[args["language"]].get(args["kind"])
        return await self._write(key, lambda: self.store.reset(key, source=source), default)

    async def _status(self, args: dict, source: str) -> dict:
        listing = await asyncio.to_thread(self.store.list_settings)
        return {**self._header(listing), "live": await self._live()}


def build_server(config_path: Path | None = None) -> Server:
    tools = _Tools(config_path)
    listed = [
        Tool(
            name=tool.name,
            description=tool.description,
            input_schema=tool.schema,
            annotations=ToolAnnotations(read_only_hint=not tool.write),
        )
        for tool in tools.tools
    ]

    async def list_tools(ctx: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        return ListToolsResult(tools=listed)

    async def call_tool(ctx: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
        return await tools.call(params.name, params.arguments or {})

    return Server(
        "omp-local-live",
        version=metadata.version("omp-local-live"),
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def _serve(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def run_stdio(config_path: Path | None = None) -> None:
    # asyncio.run would wait for the SDK's stdin reader thread, which a Python SIGINT cannot interrupt; the default
    # action ends the process at once.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    asyncio.run(_serve(build_server(config_path)))
