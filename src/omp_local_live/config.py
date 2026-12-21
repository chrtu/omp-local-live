from __future__ import annotations

import ipaddress
import math
import os
import re
import stat
import sys
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .replace import Replacements
from .settings import check_tables

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.toml"
LOCAL_CONFIG = "config.local.toml"
OVERRIDES_FILE = "overrides.toml"
OVERRIDES_SCHEMA = 1
STATE_DIR_ENV = "OMP_LOCAL_LIVE_STATE_DIR"
API_KEY_ENV = "OMP_LOCAL_LIVE_API_KEY"
LFM_VOICES = ("female", "male")
TTS_BACKENDS = ("lfm3", "mlx")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_TTS_PROFILE_NAME = re.compile(r"[a-z][a-z0-9_]*")
# No dot-only or dot-leading segment: "owner/.." would point model_dir outside models_dir.
_MODEL_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_QUANT = re.compile(r"[A-Za-z0-9_]+")
# Bearer tokens and host names: printable ASCII with no spaces, so aiohttp cannot strip or split them.
_PRINTABLE_TOKEN = re.compile(r"[!-~]+")
# Literal URL path characters only: aiohttp would treat ? # { } and % as syntax, not as part of the route.
_URL_PATH = re.compile(r"[A-Za-z0-9._~!$&'()*+,;=:@/-]+")
_MLX_ONLY_KEYS = {"model", "command", "ref_audio", "ref_text", "lang_code", "load_timeout"}


class ConfigError(ValueError):
    """A config file or value that cannot be used. The message names the file or the full key."""


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    base_path: str = "/v1"
    api_key: str = ""
    ws_connect_timeout: float = 30.0
    log_level: str = "INFO"


@dataclass
class BackendConfig:
    llama_server: str = "llama-server"
    model: str = "LiquidAI/LFM3-Audio-2B-GGUF"
    quant: str = "Q4_K_M"
    models_dir: Path = Path("models")
    context: int = 4096
    port: int = 0
    load_timeout: float = 120.0
    extra_args: list[str] = field(default_factory=list)
    log_file: Path = Path("logs/llama-server.log")

    # Slots: transcription and speech, which overlap when the user talks over an answer.
    slots: int = 2

    @property
    def repo_name(self) -> str:
        return self.model.rsplit("/", 1)[-1]

    @property
    def model_stem(self) -> str:
        return self.repo_name.removesuffix("-GGUF")

    @property
    def model_dir(self) -> Path:
        return self.models_dir / self.repo_name

    @property
    def model_file(self) -> str:
        return f"{self.model_stem}-{self.quant}.gguf"

    @property
    def mmproj_file(self) -> str:
        return f"mmproj-{self.model_stem}-{self.quant}.gguf"

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_file

    @property
    def mmproj_path(self) -> Path:
        return self.model_dir / self.mmproj_file


@dataclass
class ConversationConfig:
    voice: str = "female"
    speed: float = 1.25
    fallback_language: str = "de"
    # Symbol -> words to say, or {singular, plural}; overrides the built-in units.
    units: dict[str, str | dict[str, str]] = field(default_factory=dict)
    # Shell commands in answers are spoken as a phrase; `enabled` and per-language phrase lists (see commands.py).
    commands: dict = field(default_factory=dict)


@dataclass
class VadConfig:
    model: Path = Path("models/silero/silero_vad.onnx")
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 200
    silence_ms: int = 3000
    early_ms: int = 200
    preroll_ms: int = 300
    barge_in_ms: int = 300


@dataclass
class TtsProfile:
    backend: str = "lfm3"
    # LFM3: female or male, empty for [conversation] voice. mlx: the server's preset voice.
    voice: str = ""
    model: str = ""
    command: list[str] = field(default_factory=list)
    ref_audio: Path | None = None
    ref_text: str = ""
    lang_code: str = "auto"
    load_timeout: float = 120.0


@dataclass
class TtsConfig:
    default: str = "lfm3"
    profiles: dict[str, TtsProfile] = field(default_factory=lambda: {"lfm3": TtsProfile(backend="lfm3")})


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    replacements: Replacements = field(default_factory=lambda: Replacements({}))
    path: Path = DEFAULT_CONFIG
    # Set when the persisted overrides failed to load or validate; this Config is then the base without them.
    overrides_error: str | None = None


_SECTIONS = {"server": ServerConfig, "backend": BackendConfig, "conversation": ConversationConfig, "vad": VadConfig}


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not valid UTF-8 ({e.reason})") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    except RecursionError as e:
        raise ConfigError(f"{path}: nested too deeply") from e
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from e


def _merge(base: dict, over: dict) -> dict:
    """Tables merge key by key; any other value in `over` replaces the one in `base`."""
    merged = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _config_path(path: Path | None) -> Path:
    return (path if path is not None else DEFAULT_CONFIG).resolve()


def _file_layer(path: Path) -> dict:
    data = _read_toml(path)
    try:
        _check_file(data, path.parent)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e
    return data


def state_dir() -> Path:
    """Where the overrides live: OMP_LOCAL_LIVE_STATE_DIR if set, else the per-user state directory of the platform."""
    if env := os.environ.get(STATE_DIR_ENV):
        return Path(env).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "omp-local-live"
    xdg = os.environ.get("XDG_STATE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "state") / "omp-local-live"


@dataclass(frozen=True)
class Overrides:
    """What the MCP config tools persisted: section tables merged over the config files, then the removals."""

    revision: int = 0
    tables: dict = field(default_factory=dict)
    remove_replacements: tuple[str, ...] = ()
    remove_units: tuple[str, ...] = ()


def read_overrides(directory: Path) -> Overrides:
    """The overrides in `directory`; none before the first write. A file that does not parse or has the wrong shape
    raises ConfigError."""
    path = directory / OVERRIDES_FILE
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        if path.is_symlink():
            raise ConfigError(f"{path} is a dangling symlink") from None
        return Overrides()
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from e
    if not stat.S_ISREG(mode):
        raise ConfigError(f"{path} is not a regular file")
    data = _read_toml(path)
    if data.pop("schema", None) != OVERRIDES_SCHEMA:
        raise ConfigError(f"{path}: schema must be {OVERRIDES_SCHEMA}")
    revision = data.pop("revision", None)
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise ConfigError(f"{path}: revision must be a whole number of 0 or more")
    data.pop("updated_at", None)
    removals = {key: data.pop(key, []) for key in ("remove_replacements", "remove_units")}
    for key, names in removals.items():
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ConfigError(f"{path}: {key} must be a list of strings")
    try:
        check_tables(data)
    except ValueError as e:
        raise ConfigError(f"{path}: {e}") from e
    return Overrides(revision, data, tuple(removals["remove_replacements"]), tuple(removals["remove_units"]))


def _without(table: dict, keys: tuple[str, ...]) -> dict:
    return {key: value for key, value in table.items() if key not in keys}


def _apply_overrides(data: dict, overrides: Overrides) -> dict:
    merged = _merge(data, overrides.tables)
    if "replacements" in merged:
        merged["replacements"] = _without(merged["replacements"], overrides.remove_replacements)
    units = merged.get("conversation", {}).get("units")
    if units is not None:
        merged["conversation"] = {**merged["conversation"], "units": _without(units, overrides.remove_units)}
    return merged


def layered_data(path: Path | None = None, *, cli: dict | None = None, overrides: Overrides | None = None) -> dict:
    """The config tables merged in precedence order, lowest first: config.toml (`path`, default the checkout's);
    config.local.toml beside it, unless `path` was given; the MCP overrides; `cli` overrides; then the API key from
    the environment. Each file is checked on its own, so a schema error names the file."""
    explicit = path is not None
    path = _config_path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path} (run from a checkout or pass --config)")
    layers = [_file_layer(path)]
    local_path = path.parent / LOCAL_CONFIG
    if not explicit and local_path.is_file():
        layers.append(_file_layer(local_path))
    data: dict = {}
    for layer in layers:
        data = _merge(data, layer)
    if overrides is not None:
        data = _apply_overrides(data, overrides)
    if cli:
        data = _merge(data, cli)
    if key := os.environ.get(API_KEY_ENV):
        data = _merge(data, {"server": {"api_key": key}})
    return data


def _finite(where: str, value: object, *, positive: bool = False) -> float:
    """`value` as a finite float; an integer too large for a float is not finite."""
    kind = "finite positive number" if positive else "finite number"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{where} must be a {kind}")
    try:
        number = float(value)
    except OverflowError:
        raise ConfigError(f"{where} must be a {kind}") from None
    if not math.isfinite(number) or (positive and number <= 0):
        raise ConfigError(f"{where} must be a {kind}")
    return number


def _argv(where: str, value: object) -> list[str]:
    """A list of argv strings; NUL cannot be passed to a child process, so it is refused here."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where} must be a list of strings")
    if any("\0" in v for v in value):
        raise ConfigError(f"{where} must not contain NUL characters")
    return value


def _typed(where: str, default: object, value: object) -> object:
    """`value` as the type of the field's default; a table default (units) is checked by its own validator."""
    if isinstance(default, float):
        return _finite(where, value)
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an integer")
        return value
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string")
        return value
    if isinstance(default, Path):
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where} must be a non-blank path")
        return Path(value)
    if isinstance(default, list):
        return _argv(where, value)
    return value


def _fill(cls, data: object, base: Path, section: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{section} must be a table")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown {section} keys: {', '.join(sorted(unknown))}")
    obj = cls()
    for name, value in data.items():
        setattr(obj, name, _typed(f"{section}.{name}", getattr(obj, name), value))
    for name in known:
        current = getattr(obj, name)
        if isinstance(current, Path) and not current.is_absolute():
            setattr(obj, name, base / current)
    return obj


def _check_units(units: object) -> None:
    if not isinstance(units, dict):
        raise ConfigError("conversation.units must be a table")
    for symbol, words in units.items():
        if not symbol.strip():
            raise ConfigError("conversation.units symbols must not be blank")
        if isinstance(words, str) and words.strip():
            continue
        if isinstance(words, dict) and set(words) == {"singular", "plural"} and all(
            isinstance(w, str) and w.strip() for w in words.values()
        ):
            continue
        raise ConfigError(f"conversation.units.{symbol} must be a non-blank string or a table with singular and plural")


_COMMAND_LANGS = ("en", "de")
_COMMAND_KINDS = ("inline", "inline_plural", "inline_dative", "inline_plural_dative", "sentence", "sentence_plural")
# A phrase replaces a command in the speech budget, so a long one would break the command apart at the cap.
_PHRASE_CHARS = 200


def _check_commands(commands: object) -> None:
    if not isinstance(commands, dict):
        raise ConfigError("conversation.commands must be a table")
    for key, table in commands.items():
        if key == "enabled":
            if not isinstance(table, bool):
                raise ConfigError("conversation.commands.enabled must be true or false")
            continue
        if key not in _COMMAND_LANGS:
            raise ConfigError(f"conversation.commands.{key} is not a key; use enabled, en or de")
        if not isinstance(table, dict):
            raise ConfigError(f"conversation.commands.{key} must be a table")
        for kind, phrases in table.items():
            if kind not in _COMMAND_KINDS:
                raise ConfigError(f"conversation.commands.{key}.{kind} is not a phrase kind; use {', '.join(_COMMAND_KINDS)}")
            if not isinstance(phrases, list) or not phrases or not all(isinstance(p, str) and p.strip() for p in phrases):
                raise ConfigError(f"conversation.commands.{key}.{kind} must be a non-empty list of non-blank strings")
            if not all(len(p) <= _PHRASE_CHARS and any(c.isalpha() for c in p) for p in phrases):
                raise ConfigError(
                    f"conversation.commands.{key}.{kind} must be a list of phrases of at most {_PHRASE_CHARS} characters with a letter"
                )


def _tts_profile_fields(name: str, data: object, base: Path) -> dict:
    """A profile's values that one file can check alone; ref_audio is resolved against `base`."""
    where = f"tts.profiles.{name}"
    if not _TTS_PROFILE_NAME.fullmatch(name):
        raise ConfigError(f"tts profile names must match [a-z][a-z0-9_]*, not {name!r}")
    if not isinstance(data, dict):
        raise ConfigError(f"{where} must be a table")
    unknown = set(data) - {f.name for f in fields(TtsProfile)}
    if unknown:
        raise ConfigError(f"unknown {where} keys: {', '.join(sorted(unknown))}")
    if "backend" in data and data["backend"] not in TTS_BACKENDS:
        raise ConfigError(f"{where}.backend must be one of {', '.join(TTS_BACKENDS)}, not {data['backend']!r}")
    for key in ("voice", "model", "ref_text", "lang_code"):
        if not isinstance(data.get(key, ""), str):
            raise ConfigError(f"{where}.{key} must be a string")
    if "command" in data:
        command = _argv(f"{where}.command", data["command"])
        if not all(c.strip() for c in command):
            raise ConfigError(f"{where}.command must be a list of non-blank strings")
    resolved = dict(data)
    if "load_timeout" in data:
        resolved["load_timeout"] = _finite(f"{where}.load_timeout", data["load_timeout"], positive=True)
    resolved["ref_audio"] = None
    if "ref_audio" in data:
        raw = data["ref_audio"]
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigError(f"{where}.ref_audio must be a non-blank path")
        path = Path(raw)
        resolved["ref_audio"] = path if path.is_absolute() else base / path
    return resolved


def _tts_profile(name: str, data: dict, base: Path) -> TtsProfile:
    where = f"tts.profiles.{name}"
    if "backend" not in data:
        raise ConfigError(f"{where}.backend is required")
    profile = TtsProfile(**_tts_profile_fields(name, data, base))
    if profile.backend == "lfm3":
        mlx_keys = sorted(set(data) & _MLX_ONLY_KEYS)
        if mlx_keys:
            raise ConfigError(f"{where} sets {', '.join(mlx_keys)}, which only backend mlx uses")
        if profile.voice and profile.voice not in LFM_VOICES:
            raise ConfigError(f"{where}.voice must be female or male, not {profile.voice!r}")
        return profile
    if not profile.model.strip():
        raise ConfigError(f"{where}.model is required for backend mlx")
    if not profile.command:
        raise ConfigError(f"{where}.command is required for backend mlx")
    if not profile.voice.strip() and profile.ref_audio is None:
        raise ConfigError(f"{where} needs voice or ref_audio")
    if profile.ref_audio is not None and not profile.ref_audio.is_file():
        raise ConfigError(f"{where}.ref_audio not found: {profile.ref_audio}")
    return profile


def _tts_schema(data: object, base: Path) -> None:
    if not isinstance(data, dict):
        raise ConfigError("tts must be a table")
    unknown = set(data) - {"default", "profiles"}
    if unknown:
        raise ConfigError(f"unknown tts keys: {', '.join(sorted(unknown))}")
    raw_profiles = data.get("profiles", {})
    if not isinstance(raw_profiles, dict):
        raise ConfigError("tts.profiles must be a table of profile tables")
    for name, raw in raw_profiles.items():
        _tts_profile_fields(name, raw, base)


def _tts(data: object, base: Path) -> TtsConfig:
    if data is None:
        return TtsConfig()
    profiles = {name: _tts_profile(name, raw, base) for name, raw in data.get("profiles", {}).items()}
    if "lfm3" in profiles and profiles["lfm3"].backend != "lfm3":
        raise ConfigError("tts.profiles.lfm3 is reserved for backend lfm3; name the mlx profile something else")
    profiles.setdefault("lfm3", TtsProfile(backend="lfm3"))
    default = data.get("default", "lfm3")
    if not isinstance(default, str) or default not in profiles:
        raise ConfigError(f"tts.default {default!r} is not a profile ({', '.join(sorted(profiles))})")
    return TtsConfig(default=default, profiles=profiles)


def _is_loopback(host: str) -> bool:
    if host.lower().removesuffix(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(cfg: Config) -> None:
    s, b, c, v = cfg.server, cfg.backend, cfg.conversation, cfg.vad
    if not s.host.strip():
        raise ConfigError("server.host must not be blank")
    if not _PRINTABLE_TOKEN.fullmatch(s.host):
        raise ConfigError("server.host must not contain spaces or control characters")
    if not 1 <= s.port <= 65535:
        raise ConfigError(f"server.port must be between 1 and 65535, not {s.port}")
    if s.ws_connect_timeout <= 0:
        raise ConfigError("server.ws_connect_timeout must be positive")
    if s.log_level not in LOG_LEVELS:
        raise ConfigError(f"server.log_level must be one of {', '.join(LOG_LEVELS)}, not {s.log_level!r}")
    base = s.base_path.strip("/")
    if base and not _URL_PATH.fullmatch(base):
        raise ConfigError(
            f"server.base_path must be a plain URL path (ASCII letters, digits and ._~!$&'()*+,;=:@/-), not {s.base_path!r}"
        )
    if s.api_key and not _PRINTABLE_TOKEN.fullmatch(s.api_key):
        raise ConfigError(
            f"server.api_key (or {API_KEY_ENV}) must be printable ASCII without spaces; the value is not shown"
        )
    if not _is_loopback(s.host) and not s.api_key:
        raise ConfigError(f"server.host {s.host!r} is not loopback: set server.api_key or {API_KEY_ENV}")

    if not b.llama_server.strip():
        raise ConfigError("backend.llama_server must not be blank")
    if not _MODEL_REPO.fullmatch(b.model):
        raise ConfigError(f"backend.model must be <owner>/<repo>, not {b.model!r}")
    if not _QUANT.fullmatch(b.quant):
        raise ConfigError(f"backend.quant must be letters, digits or _, not {b.quant!r}")
    if not 0 <= b.port <= 65535:
        raise ConfigError(f"backend.port must be between 0 and 65535, not {b.port}")
    if b.slots < 1:
        raise ConfigError("backend.slots must be at least 1")
    if b.context < 1:
        raise ConfigError("backend.context must be at least 1")
    if b.load_timeout <= 0:
        raise ConfigError("backend.load_timeout must be positive")

    if not 1.0 <= c.speed <= 2.0:
        raise ConfigError("conversation.speed must be between 1.0 and 2.0")
    if c.fallback_language not in ("de", "en"):
        raise ConfigError("conversation.fallback_language must be de or en")
    if c.voice not in LFM_VOICES:
        raise ConfigError(f"conversation.voice must be female or male, not {c.voice!r}")
    _check_units(c.units)
    _check_commands(c.commands)

    if not 0 < v.threshold < 1:
        raise ConfigError("vad.threshold must be between 0 and 1")
    if not 0 < v.neg_threshold < 1:
        raise ConfigError("vad.neg_threshold must be between 0 and 1")
    if v.neg_threshold > v.threshold:
        raise ConfigError("vad.neg_threshold must not exceed vad.threshold")
    for name in ("min_speech_ms", "silence_ms", "early_ms", "preroll_ms", "barge_in_ms"):
        if getattr(v, name) < 0:
            raise ConfigError(f"vad.{name} must not be negative")
    if v.early_ms >= v.silence_ms:
        raise ConfigError("vad.early_ms must be less than vad.silence_ms")


def _replacements(data: object) -> Replacements:
    if not isinstance(data, dict):
        raise ConfigError("replacements must be a table of trigger = expansion")
    try:
        return Replacements(data)
    except ValueError as e:
        raise ConfigError(str(e)) from e


def _check_file(data: dict, base: Path) -> None:
    """The checks that need no other layer: section and key names, value types, tts profile fields."""
    unknown = set(data) - set(_SECTIONS) - {"replacements", "tts"}
    if unknown:
        raise ConfigError(f"unknown config sections: {', '.join(sorted(unknown))}")
    for name, cls in _SECTIONS.items():
        if name in data:
            _fill(cls, data[name], base, name)
    if "replacements" in data:
        _replacements(data["replacements"])
    if "tts" in data:
        _tts_schema(data["tts"], base)


def build_config(data: dict, path: Path) -> Config:
    """Validate merged config data into a Config. `path` is the config.toml it came from: relative paths resolve
    against its directory."""
    base = path.parent
    _check_file(data, base)
    cfg = Config(
        **{name: _fill(cls, data.get(name, {}), base, name) for name, cls in _SECTIONS.items()},
        tts=_tts(data.get("tts"), base),
        replacements=_replacements(data.get("replacements", {})),
        path=path,
    )
    _check(cfg)
    cfg.server.base_path = "/" + cfg.server.base_path.strip("/") if cfg.server.base_path.strip("/") else ""
    return cfg


def build_with(path: Path | None = None, *, cli: dict | None = None, overrides: Overrides) -> Config:
    """The config the loader builds from `path`, `cli` and `overrides` in place of the persisted ones. Raises ConfigError."""
    return build_config(layered_data(path, cli=cli, overrides=overrides), _config_path(path))


def load_config(path: Path | None = None, *, cli: dict | None = None, overrides_dir: Path | None = None) -> Config:
    """The config at `path`. Without a path, the checkout's config.toml with config.local.toml over it, then the
    overrides from `overrides_dir` (default state_dir()). Overrides that cannot be read or do not build leave the
    base config in place and set Config.overrides_error; a broken base config still raises."""
    config_path = _config_path(path)
    base = build_config(layered_data(path, cli=cli), config_path)
    try:
        stored = read_overrides(state_dir() if overrides_dir is None else overrides_dir)
        return build_with(path, cli=cli, overrides=stored)
    except ConfigError as e:
        return replace(base, overrides_error=str(e))
