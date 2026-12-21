import json
import re

import pytest

from omp_local_live.config import API_KEY_ENV, DEFAULT_CONFIG, ConfigError, TtsProfile, layered_data, load_config

MLX_PROFILE = 'backend = "mlx"\nmodel = "some-model"\ncommand = ["/usr/local/bin/mlx-server"]\nvoice = "af_heart"\n'


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_no_tts_table_gives_the_implicit_lfm3_profile(tmp_path):
    cfg = load_config(write(tmp_path, ""))
    assert cfg.tts.default == "lfm3"
    assert cfg.tts.profiles == {"lfm3": TtsProfile(backend="lfm3")}


def test_mlx_profile_is_loaded_with_its_defaults(tmp_path):
    cfg = load_config(write(tmp_path, f'[tts]\ndefault = "big"\n\n[tts.profiles.big]\n{MLX_PROFILE}'))
    profile = cfg.tts.profiles["big"]
    assert cfg.tts.default == "big"
    assert profile.command == ["/usr/local/bin/mlx-server"]
    assert profile.voice == "af_heart"
    assert profile.load_timeout == 120.0


def test_relative_ref_audio_resolves_against_the_config_directory(tmp_path):
    (tmp_path / "voices").mkdir()
    (tmp_path / "voices" / "me.wav").touch()
    text = (
        '[tts.profiles.clone]\nbackend = "mlx"\nmodel = "m"\ncommand = ["/x"]\n'
        'ref_audio = "voices/me.wav"\nref_text = "hello"\n'
    )
    profile = load_config(write(tmp_path, text)).tts.profiles["clone"]
    assert profile.ref_audio == (tmp_path / "voices" / "me.wav").resolve()
    assert profile.ref_text == "hello"


@pytest.mark.parametrize(
    "text, message",
    [
        ('[tts]\ndefault = "piper"\n', "tts.default 'piper' is not a profile"),
        ("[tts.profiles.p]\nvoice = 'female'\n", "tts.profiles.p.backend is required"),
        ('[tts.profiles.p]\nbackend = "piper"\n', "tts.profiles.p.backend must be one of lfm3, mlx, not 'piper'"),
        (
            '[tts.profiles.big]\nbackend = "mlx"\ncommand = ["/x"]\nvoice = "v"\n',
            "tts.profiles.big.model is required for backend mlx",
        ),
        (
            '[tts.profiles.big]\nbackend = "mlx"\nmodel = "m"\nvoice = "v"\n',
            "tts.profiles.big.command is required for backend mlx",
        ),
        (
            '[tts.profiles.big]\nbackend = "mlx"\nmodel = "m"\ncommand = ["/x"]\n',
            "tts.profiles.big needs voice or ref_audio",
        ),
        (
            '[tts.profiles.big]\nbackend = "mlx"\nmodel = "m"\ncommand = ["/x"]\nref_audio = "nope.wav"\n',
            "tts.profiles.big.ref_audio not found",
        ),
        (
            '[tts.profiles.lfm3]\nbackend = "lfm3"\nmodel = "m"\n',
            "tts.profiles.lfm3 sets model, which only backend mlx uses",
        ),
        (
            '[tts.profiles.lfm3]\nbackend = "lfm3"\nvoice = "robot"\n',
            "tts.profiles.lfm3.voice must be female or male, not 'robot'",
        ),
        ('[tts.profiles.Big]\nbackend = "lfm3"\n', "tts profile names must match"),
        ('[tts.profiles.""]\nbackend = "lfm3"\n', "tts profile names must match"),
        ('[tts.profiles.lfm3]\nbackend = "lfm3"\nspeed = 1.0\n', "unknown tts.profiles.lfm3 keys: speed"),
        (f"[tts.profiles.big]\n{MLX_PROFILE}load_timeout = 0\n", "tts.profiles.big.load_timeout must be a finite positive number"),
        (f"[tts.profiles.big]\n{MLX_PROFILE}load_timeout = nan\n", "tts.profiles.big.load_timeout must be a finite positive number"),
        (f"[tts.profiles.big]\n{MLX_PROFILE}load_timeout = inf\n", "tts.profiles.big.load_timeout must be a finite positive number"),
        (f"[tts.profiles.big]\n{MLX_PROFILE}load_timeout = -1\n", "tts.profiles.big.load_timeout must be a finite positive number"),
        (
            f"[tts.profiles.lfm3]\n{MLX_PROFILE}",
            "tts.profiles.lfm3 is reserved for backend lfm3",
        ),
        ("[tts]\nfoo = 1\n", "unknown tts keys: foo"),
        ('tts = "lfm3"\n', "tts must be a table"),
    ],
)
def test_invalid_tts_config_names_the_problem(tmp_path, text, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        load_config(write(tmp_path, text))


def test_lfm3_profile_name_keeps_an_lfm3_voice_override(tmp_path):
    cfg = load_config(write(tmp_path, '[tts.profiles.lfm3]\nbackend = "lfm3"\nvoice = "male"\n'))
    assert cfg.tts.profiles["lfm3"] == TtsProfile(backend="lfm3", voice="male")


def test_shipped_config_loads_with_the_lfm3_default():
    assert load_config(DEFAULT_CONFIG).tts.default == "lfm3"


def test_config_local_overrides_one_key_and_keeps_the_rest(tmp_path, monkeypatch):
    main = write(tmp_path, '[server]\nport = 9000\nhost = "127.0.0.1"\n')
    (tmp_path / "config.local.toml").write_text('[server]\nport = 9100\n\n[replacements]\nstandup = "Summarize"\n')
    monkeypatch.setattr("omp_local_live.config.DEFAULT_CONFIG", main)
    cfg = load_config()
    assert (cfg.server.port, cfg.server.host) == (9100, "127.0.0.1")
    assert cfg.replacements.expansions == ["Summarize"]


def test_explicit_path_skips_config_local(tmp_path):
    path = write(tmp_path, '[server]\nport = 9000\n')
    (tmp_path / "config.local.toml").write_text("[server]\nport = 9100\n")
    assert load_config(path).server.port == 9000


def test_cli_layer_overrides_the_file_and_is_validated(tmp_path):
    path = write(tmp_path, "[server]\nport = 9000\n")
    assert load_config(path, cli={"server": {"port": 9001}}).server.port == 9001
    with pytest.raises(ConfigError, match=re.escape("server.port must be between 1 and 65535, not 70000")):
        load_config(path, cli={"server": {"port": 70000}})


def test_config_that_is_not_utf8_is_a_config_error_naming_the_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_bytes(b"[server]\nhost = \"\xff\"\n")
    with pytest.raises(ConfigError, match=re.escape(f"{path}: not valid UTF-8")):
        load_config(path)


def test_config_nested_too_deeply_is_a_config_error_naming_the_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("a = " + "[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=re.escape(f"{path}: nested too deeply")):
        load_config(path)


def test_overrides_nested_too_deeply_leave_the_base_config_in_place(tmp_path):
    (tmp_path / "overrides.toml").write_text("schema = 1\na = " + "[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    cfg = load_config(write(tmp_path, ""), overrides_dir=tmp_path)
    assert "nested too deeply" in cfg.overrides_error


def test_integer_too_large_for_a_float_is_a_config_error_naming_the_key(tmp_path):
    huge = "1" + "0" * 309
    with pytest.raises(ConfigError, match=re.escape("server.ws_connect_timeout must be a finite number")):
        load_config(write(tmp_path, f"[server]\nws_connect_timeout = {huge}\n"))


def test_tts_load_timeout_too_large_for_a_float_names_the_key(tmp_path):
    huge = "1" + "0" * 309
    with pytest.raises(ConfigError, match=re.escape("tts.profiles.big.load_timeout must be a finite positive number")):
        load_config(write(tmp_path, f"[tts.profiles.big]\n{MLX_PROFILE}load_timeout = {huge}\n"))


def test_nul_in_backend_extra_args_is_a_config_error_naming_the_key(tmp_path):
    with pytest.raises(ConfigError, match=re.escape("backend.extra_args must not contain NUL characters")):
        load_config(write(tmp_path, '[backend]\nextra_args = ["a\\u0000b"]\n'))


@pytest.mark.parametrize("source", ["file", "env"])
@pytest.mark.parametrize("key", ["   ", " s3cr3t", "s3cr3t ", "s3cr3t value", "s3cr3t\nvalue"])
def test_api_key_must_be_a_printable_token_and_is_not_echoed(tmp_path, monkeypatch, source, key):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    text = '[server]\nhost = "0.0.0.0"\n'
    if source == "file":
        text += f"api_key = {json.dumps(key)}\n"
    else:
        monkeypatch.setenv(API_KEY_ENV, key)
    with pytest.raises(ConfigError, match="server.api_key") as error:
        load_config(write(tmp_path, text))
    assert "s3cr3t" not in str(error.value)


@pytest.mark.parametrize("host", ["LOCALHOST", "localhost."])
def test_localhost_spellings_are_loopback_without_an_api_key(tmp_path, monkeypatch, host):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    assert load_config(write(tmp_path, f'[server]\nhost = "{host}"\n')).server.host == host


@pytest.mark.parametrize("host", [" localhost", "localhost\x07"])
def test_padded_or_control_host_is_rejected_even_with_a_key(tmp_path, monkeypatch, host):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(ConfigError, match=re.escape("server.host must not contain spaces or control characters")):
        load_config(write(tmp_path, f'[server]\nhost = {json.dumps(host)}\napi_key = "k"\n'))


@pytest.mark.parametrize("base_path", ["/bad/{", "/test?bad", "/test#bad", "/a b", "/x\x07"])
def test_base_path_must_be_a_literal_url_prefix(tmp_path, base_path):
    with pytest.raises(ConfigError, match="server.base_path must be a plain URL path"):
        load_config(write(tmp_path, f"[server]\nbase_path = {json.dumps(base_path)}\n"))


@pytest.mark.parametrize(("base_path", "normalized"), [("/", ""), ("/v1/", "/v1"), ("v1", "/v1")])
def test_base_path_is_normalized_to_a_leading_slash_and_no_trailing_one(tmp_path, base_path, normalized):
    cfg = load_config(write(tmp_path, f"[server]\nbase_path = {json.dumps(base_path)}\n"))
    assert cfg.server.base_path == normalized


@pytest.mark.parametrize("bad", ["config.toml", "config.local.toml"])
def test_schema_error_names_the_file_it_came_from(tmp_path, monkeypatch, bad):
    main = write(tmp_path, "[server]\nport = 9000\n")
    local = tmp_path / "config.local.toml"
    local.write_text("[server]\nport = 9100\n")
    files = {"config.toml": main, "config.local.toml": local}
    files[bad].write_text("[server]\nwrong = 1\n")
    monkeypatch.setattr("omp_local_live.config.DEFAULT_CONFIG", main)
    with pytest.raises(ConfigError, match=re.escape(f"{files[bad].resolve()}: unknown server keys: wrong")):
        load_config()


def test_layered_data_on_an_explicit_path_skips_config_local(tmp_path):
    path = write(tmp_path, "[server]\nport = 9000\n")
    (tmp_path / "config.local.toml").write_text("[server]\nport = 9100\n")
    assert layered_data(path)["server"]["port"] == 9000


def test_layered_data_without_a_path_applies_config_local(tmp_path, monkeypatch):
    main = write(tmp_path, "[server]\nport = 9000\n")
    (tmp_path / "config.local.toml").write_text("[server]\nport = 9100\n")
    monkeypatch.setattr("omp_local_live.config.DEFAULT_CONFIG", main)
    assert layered_data()["server"]["port"] == 9100


def test_missing_explicit_config_names_the_path_and_the_fix(tmp_path):
    with pytest.raises(ConfigError, match="config file not found: .*missing.toml .*pass --config"):
        load_config(tmp_path / "missing.toml")


def test_env_api_key_overrides_the_file_and_opens_a_non_loopback_host(tmp_path, monkeypatch):
    path = write(tmp_path, '[server]\nhost = "0.0.0.0"\napi_key = "from-file"\n')
    monkeypatch.setenv(API_KEY_ENV, "from-env")
    assert load_config(path).server.api_key == "from-env"


def test_non_loopback_host_without_an_api_key_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(ConfigError, match=re.escape("server.host '0.0.0.0' is not loopback: set server.api_key")):
        load_config(write(tmp_path, '[server]\nhost = "0.0.0.0"\n'))


@pytest.mark.parametrize(
    "text, message",
    [
        ("[vad]\nthreshold = 1.1\n", "vad.threshold must be between 0 and 1"),
        ("[vad]\nneg_threshold = 0.6\n", "vad.neg_threshold must not exceed vad.threshold"),
        ("[vad]\nearly_ms = 3000\n", "vad.early_ms must be less than vad.silence_ms"),
        ("[server]\nport = 65536\n", "server.port must be between 1 and 65535, not 65536"),
        ("[backend]\nmodel = \"x/..\"\n", "backend.model must be <owner>/<repo>, not 'x/..'"),
        ("[backend]\nslots = 0\n", "backend.slots must be at least 1"),
        ("[backend]\nport = true\n", "backend.port must be an integer"),
        ("[conversation]\nvoice = \"robot\"\n", "conversation.voice must be female or male, not 'robot'"),
        ("[conversation]\nunits = { GB = \"  \" }\n", "conversation.units.GB must be a non-blank string"),
        ("[conversation.commands]\nenabled = \"yes\"\n", "conversation.commands.enabled must be true or false"),
        ("[conversation.commands]\nfr = {}\n", "conversation.commands.fr is not a key; use enabled, en or de"),
        ("[conversation.commands]\nen = \"x\"\n", "conversation.commands.en must be a table"),
        ("[conversation.commands.en]\ninline = []\n", "conversation.commands.en.inline must be a non-empty list of non-blank strings"),
        ("[conversation.commands.de]\nsentence = [\"  \"]\n", "conversation.commands.de.sentence must be a non-empty list of non-blank strings"),
        ("[conversation.commands.en]\nwords = [\"x\"]\n", "conversation.commands.en.words is not a phrase kind"),
        (f"[conversation.commands.en]\ninline = [\"{'x' * 201}\"]\n", "conversation.commands.en.inline must be a list of phrases of at most 200 characters with a letter"),
        ("[conversation.commands.en]\ninline = [\"\\u200b\"]\n", "conversation.commands.en.inline must be a list of phrases of at most 200 characters with a letter"),
        ("[replacements]\nstandup = \"\"\n", "replacements.standup: expansion must be a non-empty string"),
        ("[server]\nport = 9000\n[bogus]\n", "unknown config sections: bogus"),
    ],
)
def test_invalid_value_names_the_full_key(tmp_path, monkeypatch, text, message):
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(ConfigError, match=re.escape(message)):
        load_config(write(tmp_path, text))
