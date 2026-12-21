from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client

from omp_local_live import mcp_server
from omp_local_live.commands import DEFAULT_PHRASES
from omp_local_live.config import OVERRIDES_FILE, read_overrides, state_dir
from omp_local_live.mcp_server import WRITE_LIMIT, build_server
from omp_local_live.overrides import Store
from omp_local_live.settings import MAX_ENTRIES
from omp_local_live.status import STATUS_FILE, read_status


@pytest.fixture(autouse=True)
def fast_ack(monkeypatch):
    monkeypatch.setattr(mcp_server, "ACK_TIMEOUT_S", 0.05)


def calls(*steps: tuple[str, dict], config: Path | None = None):
    async def run():
        async with Client(build_server(config), raise_exceptions=True) as client:
            return [await client.call_tool(name, args) for name, args in steps]

    return asyncio.run(run())


def payload(result) -> dict:
    return json.loads(result.content[0].text)


def write_bridge_status(status: dict) -> None:
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "status.json").write_text(json.dumps(status), encoding="utf-8")


@pytest.mark.parametrize(
    "key",
    ["server.api_key", "server.port", "server.host", "backend.llama_server", "backend.models_dir", "vad.model", "log_level"],
)
def test_settings_outside_the_allow_list_are_refused(key):
    (result,) = calls(("settings_set", {"key": key, "value": "x"}))
    assert result.is_error
    assert not (state_dir() / OVERRIDES_FILE).exists()


def test_out_of_range_and_mistyped_values_are_refused():
    bounds, kind = calls(
        ("settings_set", {"key": "vad.threshold", "value": 2.0}),
        ("settings_set", {"key": "vad.silence_ms", "value": "soon"}),
    )
    assert bounds.is_error and "between" in bounds.content[0].text
    assert kind.is_error and "vad.silence_ms" in kind.content[0].text


def test_invalid_arguments_and_unknown_tools_are_refused():
    missing, extra, unknown = calls(
        ("settings_set", {"key": "vad.threshold"}),
        ("settings_get", {"key": "vad.threshold", "bogus": 1}),
        ("no_such_tool", {}),
    )
    assert missing.is_error and "invalid arguments" in missing.content[0].text
    assert extra.is_error
    assert unknown.is_error


def test_set_persists_and_a_new_server_reads_it():
    (set_result,) = calls(("settings_set", {"key": "vad.silence_ms", "value": 700}))
    body = payload(set_result)
    assert body["new"] == 700
    assert body["apply"] == "next_boundary"
    assert body["result"] == "persisted_pending"
    assert body["effective_from"] == "next utterance"

    (get_result,) = calls(("settings_get", {"key": "vad.silence_ms"}))
    (setting,) = payload(get_result)["settings"]
    assert setting == {
        "key": "vad.silence_ms",
        "value": 700,
        "source": "override",
        "apply": "next_boundary",
        "type": "integer",
        "low": 300,
        "high": 10000,
        "low_open": False,
    }


def test_settings_get_describes_strings_with_choices():
    (get_result,) = calls(("settings_get", {"key": "conversation.voice"}))
    (setting,) = payload(get_result)["settings"]
    assert setting["type"] == "string"
    assert setting["choices"] == ["female", "male"]
    assert "low" not in setting


def test_settings_get_filters_by_section():
    (get_result,) = calls(("settings_get", {"section": "vad"}))
    keys = {setting["key"] for setting in payload(get_result)["settings"]}
    assert keys and all(key.startswith("vad.") for key in keys)


def test_settings_get_names_the_default_source(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text("[vad]\nsilence_ms = 800\n", encoding="utf-8")
    (get_result,) = calls(("settings_get", {"key": "vad.threshold"}), config=config)
    (setting,) = payload(get_result)["settings"]
    assert setting["source"] == "default"


def test_identical_value_reports_unchanged():
    first, second = calls(
        ("settings_set", {"key": "vad.threshold", "value": 0.6}),
        ("settings_set", {"key": "vad.threshold", "value": 0.6}),
    )
    assert payload(first)["result"] == "persisted_pending"
    assert payload(second)["result"] == "unchanged"


def test_applied_when_the_bridge_reports_the_revision():
    write_bridge_status({"revision": 1, "applied_at": "2025-01-01T00:00:00Z", "active_call": False})
    (result,) = calls(("settings_set", {"key": "vad.threshold", "value": 0.6}))
    assert payload(result)["revision"] == 1
    assert payload(result)["result"] == "applied"


def test_bridge_status_below_the_written_revision_is_not_applied():
    write_bridge_status({"revision": 0})
    (result,) = calls(("settings_set", {"key": "vad.threshold", "value": 0.6}))
    assert payload(result)["result"] == "persisted_pending"


def test_status_ahead_of_a_removed_overrides_file_is_not_applied():
    write_bridge_status({"revision": 7})
    (result,) = calls(("settings_set", {"key": "vad.silence_ms", "value": 900}))
    assert payload(result)["revision"] == 1
    assert payload(result)["result"] == "persisted_pending"


def test_oversized_argument_error_names_the_field_not_the_value():
    (result,) = calls(("replacements_set", {"trigger": "t", "expansion": "x" * 1_000_000}))
    text = result.content[0].text
    assert result.is_error and "expansion" in text and "maxLength" in text
    assert len(text) < 200 and "xxxx" not in text


def test_status_that_is_a_fifo_is_not_read():
    state_dir().mkdir(parents=True, exist_ok=True)
    os.mkfifo(state_dir() / STATUS_FILE)
    result: list = []
    reader = threading.Thread(target=lambda: result.append(read_status(state_dir())), daemon=True)
    reader.start()
    reader.join(timeout=2)
    assert not reader.is_alive()
    assert result == [None]


def test_status_that_is_a_symlink_is_not_followed(tmp_path):
    state_dir().mkdir(parents=True, exist_ok=True)
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"revision": 3}), encoding="utf-8")
    (state_dir() / STATUS_FILE).symlink_to(target)
    assert read_status(state_dir()) is None


def test_status_nested_too_deeply_is_read_as_absent():
    state_dir().mkdir(parents=True, exist_ok=True)
    (state_dir() / STATUS_FILE).write_text('{"revision": ' + "[" * 30_000 + "]" * 30_000 + "}", encoding="utf-8")
    (result,) = calls(("status", {}))
    assert not result.is_error and payload(result)["live"]["revision"] is None


def test_status_and_settings_do_not_return_paths():
    status, settings = calls(("status", {}), ("settings_get", {}))
    for result in (status, settings):
        assert "_path" not in result.content[0].text and str(state_dir()) not in result.content[0].text


def test_live_values_that_are_not_scalars_are_not_echoed():
    write_bridge_status({"revision": 1, "active_call": [[[]]]})
    (result,) = calls(("status", {}))
    assert payload(result)["live"] == {
        "revision": 1,
        "applied_at": None,
        "active_call": None,
        "last_error": None,
        "overrides_error": None,
    }


def test_ctrl_c_stops_the_stdio_server_at_once():
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from omp_local_live.mcp_server import run_stdio; print('ready', flush=True); run_stdio()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline() == "ready\n"
        child.send_signal(signal.SIGINT)
        _, err = child.communicate(timeout=10)
    finally:
        child.kill()
    assert child.returncode == -signal.SIGINT and "Traceback" not in err


def test_bridge_reporting_an_overrides_error_is_not_applied():
    write_bridge_status({"revision": 1, "overrides_error": "bad overrides"})
    (result,) = calls(("settings_set", {"key": "vad.threshold", "value": 0.6}))
    assert payload(result)["result"] == "persisted_pending"


def test_reset_returns_the_config_value_and_names_its_source(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text("[vad]\nsilence_ms = 800\n", encoding="utf-8")
    calls(("settings_set", {"key": "vad.silence_ms", "value": 700}), config=config)

    (result,) = calls(("settings_reset", {"key": "vad.silence_ms"}), config=config)
    body = payload(result)
    assert (body["old"], body["new"], body["result"]) == (700, 800, "persisted_pending")

    (get_result,) = calls(("settings_get", {"key": "vad.silence_ms"}), config=config)
    assert payload(get_result)["settings"][0]["source"] == "config.toml"


def test_secrets_from_config_are_never_returned(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\napi_key = "sk-canary-123"\n', encoding="utf-8")
    results = calls(
        ("settings_get", {}),
        ("status", {}),
        ("replacements_list", {}),
        config=config,
    )
    for result in results:
        assert "sk-canary-123" not in result.content[0].text


def test_replacements_round_trip():
    set_one, listed, removed, after = calls(
        ("replacements_set", {"trigger": "standup", "expansion": "summarize what changed since yesterday"}),
        ("replacements_list", {}),
        ("replacements_remove", {"trigger": "standup"}),
        ("replacements_list", {}),
    )
    assert payload(set_one)["result"] == "persisted_pending"
    expected = {"trigger": "standup", "expansion": "summarize what changed since yesterday", "source": "override"}
    assert expected in payload(listed)["entries"]
    assert payload(removed)["old"] == "summarize what changed since yesterday"
    assert payload(after)["entries"] == []


def test_units_round_trip():
    set_one, listed = calls(
        ("units_set", {"symbol": "ms", "spoken": "milliseconds"}),
        ("units_list", {}),
    )
    assert payload(set_one)["apply"] == "next_answer"
    assert {"symbol": "ms", "spoken": "milliseconds", "source": "override"} in payload(listed)["entries"]


def test_command_speech_enable_and_phrases():
    enable, phrases, drop, after = calls(
        ("command_replacement_set_enabled", {"enabled": False}),
        ("command_replacement_set_phrases", {"language": "en", "kind": "inline", "phrases": ["run the tests"]}),
        ("command_replacement_remove_phrases", {"language": "en", "kind": "inline"}),
        ("command_replacement_list", {}),
    )
    assert payload(enable)["new"] is False
    assert payload(phrases)["new"] == ["run the tests"]
    assert payload(drop)["result"] == "persisted_pending"
    body = payload(after)
    assert body["enabled"] is False
    assert body["phrases"]["en"]["inline"] == list(DEFAULT_PHRASES["en"]["inline"])


def test_command_phrase_changes_report_the_built_in_phrases_they_replace():
    phrases, drop = calls(
        ("command_replacement_set_phrases", {"language": "en", "kind": "inline", "phrases": ["run the tests"]}),
        ("command_replacement_remove_phrases", {"language": "en", "kind": "inline"}),
    )
    assert payload(phrases)["old"] == list(DEFAULT_PHRASES["en"]["inline"])
    assert payload(drop)["new"] == list(DEFAULT_PHRASES["en"]["inline"])


def test_concurrent_writes_all_persist():
    async def run():
        async with Client(build_server(), raise_exceptions=True) as client:
            await asyncio.gather(
                *(
                    client.call_tool("replacements_set", {"trigger": f"t{i}", "expansion": f"e{i}"})
                    for i in range(5)
                )
            )
            return await client.call_tool("replacements_list", {})

    entries = payload(asyncio.run(run()))["entries"]
    assert sorted(entry["trigger"] for entry in entries) == [f"t{i}" for i in range(5)]


def test_concurrent_sets_report_the_value_each_one_replaced(fast_ack):
    async def run():
        async with Client(build_server(), raise_exceptions=True) as client:
            return await asyncio.gather(
                *(
                    client.call_tool("settings_set", {"key": "vad.threshold", "value": round(0.5 + 0.01 * (i + 1), 2)})
                    for i in range(12)
                )
            )

    changes = sorted((payload(result) for result in asyncio.run(run())), key=lambda change: change["revision"])
    assert changes[0]["old"] == 0.5
    for before, after in zip(changes, changes[1:]):
        assert after["old"] == before["new"]


def test_write_rate_limit_refuses_the_next_change():
    steps = [
        (
            "settings_set",
            {"key": "vad.threshold", "value": round(0.5 + 0.01 * (i + 1), 2)},
        )
        for i in range(WRITE_LIMIT + 1)
    ]
    *accepted, refused = calls(*steps)
    assert not any(result.is_error for result in accepted)
    assert refused.is_error and "rate_limited" in refused.content[0].text


def test_unchanged_writes_do_not_use_up_the_write_budget():
    steps = [("settings_set", {"key": "vad.threshold", "value": 0.5})] * (WRITE_LIMIT + 1)
    assert not any(result.is_error for result in calls(*steps))


def test_writes_that_fail_do_not_use_up_the_write_budget():
    state_dir().write_text("a file, not the state directory", encoding="utf-8")
    steps = [("settings_set", {"key": "vad.threshold", "value": 0.5})] * (WRITE_LIMIT + 1)
    results = calls(*steps)
    assert all(result.is_error for result in results)
    assert not any("rate_limited" in result.content[0].text for result in results)


def test_rejected_writes_do_not_use_up_the_write_budget():
    rejected = [("settings_set", {"key": "vad.threshold", "value": 2.0})] * WRITE_LIMIT
    accepted = [("settings_set", {"key": "vad.threshold", "value": 0.5})] * WRITE_LIMIT
    results = calls(*rejected, *accepted)
    assert all(result.is_error for result in results[:WRITE_LIMIT])
    assert not any(result.is_error for result in results[WRITE_LIMIT:])


def test_broken_overrides_file_is_reported_by_status():
    state_dir().mkdir(parents=True, exist_ok=True)
    (state_dir() / OVERRIDES_FILE).write_text("[vad\n", encoding="utf-8")
    write_bridge_status({"revision": None, "applied_at": None, "last_error": "boom", "active_call": False})
    (result,) = calls(("status", {}))
    body = payload(result)
    assert body["overrides_error"]
    assert body["revision"] is None
    assert body["live"] == {
        "revision": None,
        "applied_at": None,
        "active_call": False,
        "last_error": "boom",
        "overrides_error": None,
    }


def test_concurrent_sets_near_the_entry_cap_keep_the_overrides_loadable():
    Store(state_dir()).set("replacements", {f"t{i}": "e" for i in range(MAX_ENTRIES - 2)}, source="test")

    async def run():
        async with Client(build_server(), raise_exceptions=True) as client:
            return await asyncio.gather(
                *(client.call_tool("replacements_set", {"trigger": f"n{i}", "expansion": "x"}) for i in range(6))
            )

    results = asyncio.run(run())
    accepted = [result for result in results if not result.is_error]
    refused = [result for result in results if result.is_error]
    assert len(accepted) == 2
    assert all(f"at most {MAX_ENTRIES} entries" in result.content[0].text for result in refused)
    assert len(read_overrides(state_dir()).tables["replacements"]) == MAX_ENTRIES
