import json
import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor

import pytest

from omp_local_live.config import OVERRIDES_FILE, STATE_DIR_ENV, ConfigError, load_config, state_dir
from omp_local_live.overrides import AUDIT_FILE, LOCK_FILE, TMP_FILE, Change, Result, Store

BASE = (
    "[vad]\nthreshold = 0.5\nneg_threshold = 0.35\nsilence_ms = 3000\n"
    '[replacements]\n"good morning" = "hello team"\n'
    '[conversation.units]\nkm = "kilometres"\n'
)


@pytest.fixture
def env(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(BASE)
    state = tmp_path / "state"
    return Store(state, config_path=config), config, state


def load(config, state, cli=None):
    return load_config(config, cli=cli, overrides_dir=state)


def test_overrides_sit_between_the_file_and_the_cli(env):
    store, config, state = env
    store.set("vad.silence_ms", 1500, source="test")
    assert load(config, state).vad.silence_ms == 1500
    assert load(config, state, cli={"vad": {"silence_ms": 900}}).vad.silence_ms == 900


def test_unset_restores_the_file_value_and_each_write_bumps_the_revision(env):
    store, config, state = env
    first = store.set("vad.silence_ms", 1500, source="test")
    assert first == Result(1, (Change("vad.silence_ms", None, 1500),))
    second = store.reset("vad.silence_ms", source="test")
    assert second == Result(2, (Change("vad.silence_ms", 1500, None),))
    assert load(config, state).vad.silence_ms == 3000


def test_setting_the_stored_value_again_changes_nothing(env):
    store, _, state = env
    store.set("vad.silence_ms", 1500, source="test")
    assert store.set("vad.silence_ms", 1500, source="test") == Result(1, ())
    assert len((state / AUDIT_FILE).read_text().splitlines()) == 1


@pytest.mark.parametrize(
    "key",
    [
        "server.api_key",
        "server.port",
        "backend.llama_server",
        "backend.models_dir",
        "backend.quant",
        "tts.default",
        "vad.nope",
    ],
)
def test_keys_outside_the_allow_list_are_refused_and_nothing_is_written(env, key):
    store, _, state = env
    with pytest.raises(ValueError, match="is not a runtime setting"):
        store.set(key, "x", source="test")
    assert not (state / OVERRIDES_FILE).exists()


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("vad.threshold", 0.99, "vad.threshold must be between 0.05 and 0.95"),
        ("vad.silence_ms", 100, "vad.silence_ms must be between 300 and 10000"),
        ("vad.silence_ms", 1500.0, "vad.silence_ms must be a whole number"),
        ("vad.silence_ms", True, "vad.silence_ms must be a number"),
        ("conversation.speed", 2.5, "conversation.speed must be between 1.0 and 2.0"),
        ("backend.slots", 0, "backend.slots must be between 1 and 8"),
        ("server.ws_connect_timeout", 0, "server.ws_connect_timeout must be greater than 0"),
        ("server.ws_connect_timeout", 301, "server.ws_connect_timeout must be between 0 and 300"),
        ("backend.context", 131073, "backend.context must be between 1 and 131072"),
        ("backend.context", 10**30, "backend.context must be between 1 and 131072"),
        ("backend.slots", 9, "backend.slots must be between 1 and 8"),
        ("backend.load_timeout", 601, "backend.load_timeout must be between 0 and 600"),
        ("vad.early_ms", 10001, "vad.early_ms must be between 0 and 10000"),
        ("vad.threshold", float("nan"), "vad.threshold must be a finite number"),
        ("conversation.speed", float("inf"), "conversation.speed must be a finite number"),
    ],
)
def test_out_of_bounds_values_name_the_key_and_the_bound(env, key, value, message):
    store, _, state = env
    with pytest.raises(ValueError, match=re.escape(message)):
        store.set(key, value, source="test")
    assert not (state / OVERRIDES_FILE).exists()


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("vad.neg_threshold", 0.9, "vad.neg_threshold must not exceed vad.threshold"),
        ("vad.early_ms", 4000, "vad.early_ms must be less than vad.silence_ms"),
    ],
)
def test_cross_field_rules_refuse_the_write(env, key, value, message):
    store, _, state = env
    with pytest.raises(ConfigError, match=re.escape(message)):
        store.set(key, value, source="test")
    assert not (state / OVERRIDES_FILE).exists()


def test_replacements_and_units_can_be_removed_from_the_file_and_restored(env):
    store, config, state = env
    store.set("replacements.stand up", "stand up now", source="test")
    assert load(config, state).replacements.mapping == {"good morning": "hello team", "stand up": "stand up now"}
    store.remove("replacements.good morning", source="test")
    assert load(config, state).replacements.mapping == {"stand up": "stand up now"}
    store.set("replacements.good morning", "hi", source="test")
    assert load(config, state).replacements.mapping == {"good morning": "hi", "stand up": "stand up now"}
    store.remove("conversation.units.km", source="test")
    store.set("conversation.units.mi", "miles", source="test")
    units = load(config, state).conversation.units
    assert "km" not in units and units["mi"] == "miles"


def test_reset_of_a_replacement_restores_the_config_entry_instead_of_removing_it(env):
    store, config, state = env
    store.set("replacements.good morning", "hi", source="test")
    store.reset("replacements.good morning", source="test")
    assert load(config, state).replacements.mapping == {"good morning": "hello team"}


def test_setting_a_replacements_table_lifts_removals_under_it(env):
    store, config, state = env
    store.remove("replacements.good morning", source="test")
    store.set("replacements", {"good morning": "hi"}, source="test")
    assert load(config, state).replacements.mapping == {"good morning": "hi"}


def test_remove_of_a_key_only_in_overrides_leaves_no_removal_behind(env):
    store, config, state = env
    store.set("replacements.stand up", "stand up now", source="test")
    store.remove("replacements.stand up", source="test")
    assert store.list_settings()["removed"] == []
    assert "stand up" not in load(config, state).replacements.mapping


def test_list_settings_reports_a_refused_file_and_the_base_config(env):
    store, _, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text("schema = 1\nrevision = 1\nvad = 5\n")
    listing = store.list_settings()
    assert listing["revision"] is None
    assert "vad is not a runtime setting" in listing["overrides_error"]
    assert any(entry["key"] == "vad.silence_ms" and entry["source"] == "config" for entry in listing["settings"])


def test_command_replacement_values_are_validated_before_they_are_written(env):
    store, config, state = env
    store.set("conversation.commands.enabled", True, source="test")
    with pytest.raises(ConfigError, match=re.escape("conversation.commands.enabled must be true or false")):
        store.set("conversation.commands.enabled", "yes", source="test")
    with pytest.raises(ConfigError):
        store.set("conversation.commands.en.inline", ["   "], source="test")
    assert load(config, state).conversation.commands == {"enabled": True}


def test_out_of_bounds_hand_edit_falls_back_to_the_config_and_blocks_writes(env):
    store, config, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text("schema = 1\nrevision = 1\n[vad]\nthreshold = 0.99\n")
    cfg = load(config, state)
    assert cfg.vad.threshold == 0.5
    assert "vad.threshold must be between 0.05 and 0.95" in cfg.overrides_error
    with pytest.raises(ConfigError):
        store.set("vad.silence_ms", 1500, source="test")
    assert (state / OVERRIDES_FILE).read_text() == "schema = 1\nrevision = 1\n[vad]\nthreshold = 0.99\n"


def test_unparseable_overrides_file_falls_back_to_the_config_and_is_not_overwritten(env):
    store, config, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text("not = toml [")
    assert load(config, state).overrides_error is not None
    with pytest.raises(ConfigError):
        store.set("vad.silence_ms", 1500, source="test")
    assert (state / OVERRIDES_FILE).read_text() == "not = toml ["


@pytest.mark.parametrize(
    "key, value", [("replacements", 5), ("replacements", ["a"]), ("conversation.units", "x")]
)
def test_open_tables_must_be_tables_in_the_store(env, key, value):
    store, _, state = env
    with pytest.raises(ValueError, match="must be a table"):
        store.set(key, value, source="test")
    assert not (state / OVERRIDES_FILE).exists()


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("replacements.long", "a" * 201, "replacements.long must be at most 200 characters"),
        ("replacements.bad\x01", "x", "replacements.bad\x01 must not contain control characters"),
        ("replacements.newline", "a\nb", "replacements.newline must not contain control characters"),
        ("conversation.units.km", "\udcff", "conversation.units.km must be valid unicode text"),
    ],
)
def test_open_table_text_is_capped_and_printable(env, key, value, message):
    store, _, state = env
    with pytest.raises(ValueError, match=re.escape(message)):
        store.set(key, value, source="test")
    assert not (state / OVERRIDES_FILE).exists()


def test_open_tables_hold_at_most_200_entries(env):
    _, config, state = env
    state.mkdir()
    entries = "".join(f'"t{n}" = "x"\n' for n in range(201))
    (state / OVERRIDES_FILE).write_text(f"schema = 1\nrevision = 1\n[replacements]\n{entries}")
    cfg = load(config, state)
    assert "replacements must have at most 200 entries" in cfg.overrides_error


@pytest.mark.parametrize(
    "text", ["replacements = 5", 'replacements = ["a"]', '[[replacements]]\nx = "y"', '[conversation]\nunits = "x"']
)
def test_open_tables_in_a_hand_edit_must_be_tables(env, text):
    _, config, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text(f"schema = 1\nrevision = 1\n{text}\n")
    cfg = load(config, state)
    assert cfg.overrides_error is not None
    assert cfg.replacements.mapping == {"good morning": "hello team"}


@pytest.mark.parametrize(
    "text",
    ['say "hi"', "back\\slash", "a]b", 'x"""y', "unicode é ✓ 𝄞", "[server]", "q'q"],
)
def test_text_that_needs_toml_escapes_round_trips_through_the_file(env, text):
    store, config, state = env
    store.set(f"replacements.{text}", text, source="test")
    assert load(config, state).replacements.mapping[text] == text


def test_text_that_would_inject_a_table_is_refused_and_nothing_is_written(env):
    store, config, state = env
    with pytest.raises(ValueError, match="control"):
        store.set("replacements.hi", "\n[server]\napi_key = 'x'", source="test")
    assert not (state / OVERRIDES_FILE).exists()
    assert load(config, state).server.api_key != "x"


def test_a_failed_fsync_leaves_the_previous_overrides_file_intact(env, monkeypatch):
    store, config, state = env
    store.set("vad.silence_ms", 1500, source="test")
    before = (state / OVERRIDES_FILE).read_bytes()

    def fail(fd):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="disk gone"):
        store.set("vad.silence_ms", 1600, source="test")
    monkeypatch.undo()
    assert (state / OVERRIDES_FILE).read_bytes() == before
    assert load(config, state).vad.silence_ms == 1500


def test_concurrent_writers_do_not_lose_each_others_changes(env):
    store, _, state = env

    def writer(key, values):
        for value in values:
            store.set(key, value, source=key)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(writer, "vad.min_speech_ms", range(51, 71)),
            pool.submit(writer, "vad.preroll_ms", range(1, 21)),
        ]
        for future in futures:
            future.result()
    listing = store.list_settings()
    values = {entry["key"]: entry["value"] for entry in listing["settings"]}
    assert listing["revision"] == 40
    assert values["vad.min_speech_ms"] == 70
    assert values["vad.preroll_ms"] == 20


def test_each_write_is_audited_with_its_revision_source_and_changes(env):
    store, _, state = env
    store.set("vad.silence_ms", 1500, source="mcp-test")
    record = json.loads((state / AUDIT_FILE).read_text().splitlines()[-1])
    assert record["revision"] == 1
    assert record["source"] == "mcp-test"
    assert record["changes"] == [{"key": "vad.silence_ms", "old": None, "new": 1500}]


def test_the_overrides_file_is_private_and_no_temp_file_is_left(env):
    store, _, state = env
    store.set("vad.silence_ms", 1500, source="test")
    assert stat.S_IMODE((state / OVERRIDES_FILE).stat().st_mode) == 0o600
    assert stat.S_IMODE(state.stat().st_mode) == 0o700
    assert not (state / TMP_FILE).exists()


def test_a_planted_temp_file_symlink_is_replaced_not_followed(env, tmp_path):
    store, _, state = env
    state.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (state / TMP_FILE).symlink_to(victim)
    store.set("vad.silence_ms", 1500, source="test")
    assert victim.read_text() == "keep"
    assert not (state / TMP_FILE).exists()


def test_a_planted_lock_file_symlink_is_refused(env, tmp_path):
    store, _, state = env
    state.mkdir()
    victim = tmp_path / "victim"
    (state / LOCK_FILE).symlink_to(victim)
    with pytest.raises(OSError):
        store.set("vad.silence_ms", 1500, source="test")
    assert not victim.exists()
    assert not (state / OVERRIDES_FILE).exists()


def test_an_unreadable_state_dir_is_made_private_again(env):
    store, _, state = env
    state.mkdir()
    state.chmod(0)
    store.set("vad.silence_ms", 1500, source="test")
    assert stat.S_IMODE(state.stat().st_mode) == 0o700


@pytest.mark.parametrize("kind", ["dangling", "directory"])
def test_a_non_file_overrides_path_is_refused_and_nothing_is_written(env, kind):
    store, config, state = env
    state.mkdir()
    path = state / OVERRIDES_FILE
    if kind == "dangling":
        path.symlink_to(state / "nowhere")
    else:
        path.mkdir()
    assert load(config, state).overrides_error is not None
    with pytest.raises(ConfigError):
        store.set("vad.silence_ms", 1500, source="test")
    assert not (state / TMP_FILE).exists()


def test_an_overrides_file_that_cannot_be_stat_ed_is_reported(env):
    _, config, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text("schema = 1\nrevision = 1\n")
    state.chmod(0)
    try:
        assert "cannot read" in load(config, state).overrides_error
    finally:
        state.chmod(0o700)


def test_a_wrongly_shaped_table_in_the_file_is_refused_before_it_is_edited(env):
    store, config, state = env
    state.mkdir()
    (state / OVERRIDES_FILE).write_text("schema = 1\nrevision = 1\nvad = 5\n")
    assert "vad is not a runtime setting" in load(config, state).overrides_error
    with pytest.raises(ConfigError, match="vad is not a runtime setting"):
        store.set("vad.silence_ms", 1500, source="test")
    assert (state / OVERRIDES_FILE).read_text() == "schema = 1\nrevision = 1\nvad = 5\n"


def test_list_settings_reports_where_each_value_comes_from(env):
    store, _, _ = env
    store.set("vad.silence_ms", 1500, source="test")
    settings = {entry["key"]: entry for entry in store.list_settings()["settings"]}
    assert settings["vad.silence_ms"]["value"] == 1500
    assert settings["vad.silence_ms"]["source"] == "overrides"
    assert settings["vad.silence_ms"]["apply"] == "next_boundary"
    assert settings["vad.threshold"]["source"] == "config"
    assert settings["replacements.good morning"]["value"] == "hello team"
    assert settings["replacements.good morning"]["source"] == "config"


def test_every_test_runs_in_its_own_state_dir(tmp_path):
    assert state_dir() == tmp_path / "state"


def test_state_dir_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(STATE_DIR_ENV, str(tmp_path / "state"))
    assert state_dir() == tmp_path / "state"
