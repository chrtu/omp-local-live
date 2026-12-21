"""A client peer against the real bridge and call under `run`: signaling, sideband and teardown. A stand-in replaces
llama-server, and no VAD or speech model is needed."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
from contextlib import asynccontextmanager
from types import SimpleNamespace

import aiohttp
import pytest

from omp_client import OmpClient
from omp_local_live import call as call_mod
from omp_local_live.config import Config
from omp_local_live.server import run
from test_admission import _free_port
from test_backend import _cfg, _http_child


@pytest.fixture
async def bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(call_mod.Call, "_make_detector", lambda self: SimpleNamespace(feed=lambda samples: ()))
    child = _http_child(tmp_path)
    cfg = Config(backend=_cfg(tmp_path, child))
    cfg.server.port = _free_port()
    task = asyncio.create_task(run(cfg))
    base = f"http://127.0.0.1:{cfg.server.port}"
    async with aiohttp.ClientSession() as http:
        for _ in range(100):
            try:
                await http.get(f"{base}/healthz")
                break
            except aiohttp.ClientConnectorError:
                await asyncio.sleep(0.05)
    yield SimpleNamespace(base=f"{base}/v1", child=str(child))
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert model_pids(str(child)) == []


def model_pids(child: str) -> list[int]:
    """The stand-in's processes, without the watchdog shell that has the same path among its arguments."""
    out = subprocess.run(["ps", "-axww", "-o", "pid=,args="], capture_output=True, text=True).stdout
    return [int(line.split()[0]) for line in out.splitlines() if child in line and "watchdog" not in line]


@asynccontextmanager
async def calling(bridge):
    client = OmpClient(bridge.base)
    try:
        await client.connect()
        await client.wait_for("session.started", timeout=10)
        yield client
    finally:
        with contextlib.suppress(ConnectionError):
            await client.close(graceful=False)


async def until(condition, timeout: float) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.05)


async def test_a_call_connects_and_its_close_stops_the_model(bridge):
    async with calling(bridge) as client:
        assert len(model_pids(bridge.child)) == 1
        await client.send({"type": "session.close"})
        await until(lambda: client.ws.closed, 5)
    assert model_pids(bridge.child) == []


async def test_a_model_that_dies_ends_the_call_without_waiting_for_speech(bridge):
    async with calling(bridge) as client:
        (pid,) = model_pids(bridge.child)
        os.kill(pid, signal.SIGKILL)
        _, event = await client.wait_for("error", timeout=5)
        assert event["error"]["message"] == "local live bridge: the voice model stopped"
        await until(lambda: client.ws.closed, 5)
    async with calling(bridge):
        assert len(model_pids(bridge.child)) == 1


async def test_a_client_that_stops_reading_keeps_neither_the_model_nor_the_slot(bridge, monkeypatch):
    monkeypatch.setattr(call_mod, "CLOSE_STEP_SECONDS", 0.5)
    async with calling(bridge) as client:
        client.ws._response.connection.transport.pause_reading()
        update = {"type": "session.update", "session": {"instructions": "x" * 900_000}}  # echoed in each reply
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(1.5):
                while True:
                    await client.send(update)
        await client.pc.close()
        await until(lambda: model_pids(bridge.child) == [], 5)
        async with calling(bridge):
            assert len(model_pids(bridge.child)) == 1
