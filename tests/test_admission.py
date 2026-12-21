"""HTTP admission in front of a call: Host and Origin, the API key, offer checks, one live call, sideband gating."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from unittest import mock

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import AUDIO_OFFER, AUDIO_SECTION
from omp_local_live import server as server_mod
from omp_local_live import sdp
from omp_local_live.backend import BackendError
from omp_local_live.config import load_config
from omp_local_live.sdp import MAX_SDP_BYTES
from omp_local_live.server import MAX_WS_MESSAGE, run

ROOT = Path(__file__).resolve().parents[1]
CALLS = "/v1/realtime/calls"
SIDEBAND = "/v1/realtime"
SDP = {"Content-Type": "application/sdp"}
ANSWER = "v=0\r\n"


class FakeBackend:
    load_seconds = 0.0
    pid = 0
    base_url = "http://127.0.0.1:0"


class World:
    """What the fake Call records, and how its start behaves."""

    def __init__(self):
        self.calls: list[FakeCall] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.close_release = asyncio.Event()
        self.close_release.set()
        self.start_error: Exception | None = None
        self.close_error: Exception | None = None
        self.stops = 0
        self.handler: asyncio.Task | None = None
        self.preflights = 0
        self.preflight_started = asyncio.Event()
        self.preflight_release = asyncio.Event()
        self.preflight_release.set()


class FakeCall:
    def __init__(self, world: World):
        self.world = world
        self.id = f"rtc_fake{len(world.calls)}"
        world.calls.append(self)
        self.backend = FakeBackend()
        self.ready = False
        self.closing = False
        self.closed = asyncio.Event()
        self.ws = None

    async def start(self, offer: str) -> str:
        self.world.handler = asyncio.current_task()
        self.world.started.set()
        await self.world.release.wait()
        if self.world.start_error is not None:
            raise self.world.start_error
        self.ready = True
        return ANSWER

    async def serve_sideband(self, ws, transport) -> None:
        self.ws = ws
        async for _ in ws:
            pass

    async def close(self, reason: str) -> None:
        self.closing = True
        try:
            await self.world.close_release.wait()
            self.world.stops += 1
            if self.world.close_error is not None:
                raise self.world.close_error
        finally:
            self.closed.set()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _raw_status(port: int, head: str) -> int:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(head.replace("\n", "\r\n").encode() + b"\r\n")
    status_line = await reader.readline()
    writer.close()
    return int(status_line.split()[1])


@pytest.mark.parametrize("head, status", [
    ("GET /healthz HTTP/1.1\nHost: 127.0.0.1:{port}\nHost: 127.0.0.1:{port}\n", 400),
    ("GET /healthz HTTP/1.1\n", 400),
    ("GET /healthz HTTP/1.1\nHost: 127.0.0.1:{port}\n", 200),
    ("GET http://127.0.0.1:{port}/healthz HTTP/1.1\nHost: 127.0.0.1:{port}\n", 200),
    ("GET http://evil.example/healthz HTTP/1.1\nHost: 127.0.0.1:{port}\n", 400),
    ("GET http://evil.example/healthz HTTP/1.1\nHost: evil.example\n", 421),
], ids=["repeated-host", "no-host", "origin-form", "absolute-agrees", "absolute-disagrees", "absolute-foreign"])
async def test_host_header_and_absolute_target_are_checked_together(head: str, status: int):
    async with serving() as (_, _, port):
        assert await _raw_status(port, head.format(port=port)) == status


@pytest.mark.parametrize("host, status", [("bridge.lan", 200), ("0.0.0.0", 421)])
async def test_configured_host_is_admitted_but_a_wildcard_is_not(host: str, status: int):
    port = _free_port()
    cfg = _config(port, "s3cret")
    cfg.server.host = host
    app = server_mod.Bridge(cfg, frozenset({port})).app()
    async with TestClient(TestServer(app, host="127.0.0.1", port=port)) as client:
        assert (await client.get("/healthz", headers={"Host": f"{host}:{port}"})).status == status


async def test_inherited_listener_port_is_admitted_not_the_configured_one():
    world = World()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        listener_port = sock.getsockname()[1]
        config_port = _free_port()
        with mock.patch.object(server_mod, "Call", lambda _cfg: FakeCall(world)):
            task = asyncio.ensure_future(run(_config(config_port), [sock]))
            try:
                async with aiohttp.ClientSession() as http:
                    for _ in range(100):
                        try:
                            await http.get(f"http://127.0.0.1:{listener_port}/healthz")
                            break
                        except aiohttp.ClientConnectorError:
                            await asyncio.sleep(0.05)
                    async with http.get(f"http://127.0.0.1:{listener_port}/healthz") as r:
                        assert r.status == 200
                    async with http.get(f"http://127.0.0.1:{listener_port}/healthz",
                                        headers={"Host": f"127.0.0.1:{config_port}"}) as r:
                        assert r.status == 421
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


def _config(port: int, api_key: str = ""):
    cfg = load_config(ROOT / "config.toml")
    cfg.server.port = port
    cfg.server.api_key = api_key
    return cfg


@asynccontextmanager
async def serving(api_key: str = ""):
    port = _free_port()
    world = World()

    async def check(body: bytes) -> str:
        world.preflights += 1
        world.preflight_started.set()
        await world.preflight_release.wait()
        return await sdp.check_offer(body)

    with mock.patch.object(server_mod, "Call", lambda _cfg: FakeCall(world)), \
            mock.patch.object(server_mod, "check_offer", check):
        app = server_mod.Bridge(_config(port, api_key), frozenset({port})).app()
        async with TestClient(TestServer(app, host="127.0.0.1", port=port)) as client:
            yield client, world, port


@asynccontextmanager
async def running(world: World):
    """The bridge under `run`, as in production. `serving` uses TestServer, which has its own runner settings."""
    port = _free_port()
    with mock.patch.object(server_mod, "Call", lambda _cfg: FakeCall(world)):
        task = asyncio.ensure_future(run(_config(port)))
        try:
            async with aiohttp.ClientSession(f"http://127.0.0.1:{port}") as http:
                for _ in range(100):
                    try:
                        await http.get("/healthz")
                        break
                    except aiohttp.ClientConnectorError:
                        await asyncio.sleep(0.05)
                yield http, task
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def test_an_offer_dropped_during_the_model_load_frees_the_slot():
    world = World()
    world.release.clear()
    async with running(world) as (http, _):
        dropped = asyncio.ensure_future(http.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.started.wait(), 2)
        dropped.cancel()
        await asyncio.wait_for(world.calls[0].closed.wait(), 2)
        world.release.set()
        async with http.post(CALLS, data=AUDIO_OFFER, headers=SDP) as r:
            assert r.status == 201


async def test_an_offer_waiting_for_the_last_call_to_close_is_not_admitted_once_shutdown_begins():
    world = World()
    async with running(world) as (http, bridge):
        async with http.post(CALLS, data=AUDIO_OFFER, headers=SDP) as r:
            assert r.status == 201
        world.close_release.clear()
        closing = asyncio.ensure_future(world.calls[0].close("hangup"))
        waiting = asyncio.ensure_future(http.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.sleep(0.1)
        bridge.cancel()
        await asyncio.sleep(0.1)
        world.close_release.set()
        await asyncio.wait({closing, waiting}, timeout=5)
        await asyncio.gather(waiting, return_exceptions=True)
        assert len(world.calls) == 1


async def test_foreign_host_is_refused_before_any_model_starts():
    async with serving() as (client, world, _):
        assert (await client.get("/healthz", headers={"Host": "evil.example"})).status == 421
        r = await client.post(CALLS, data=AUDIO_OFFER, headers={**SDP, "Host": "evil.example"})
        assert r.status == 421
        assert await r.json() == {"error": {"message": "unexpected Host header"}}
    assert world.calls == []


@pytest.mark.parametrize("host, status", [
    ("127.0.0.1:{port}", 201),
    ("LOCALHOST:{port}", 201),
    ("[::1]:{port}", 201),
    ("localhost", 421),
    ("127.0.0.1:1", 421),
])
async def test_host_must_name_loopback_and_this_port(host: str, status: int):
    async with serving() as (client, _, port):
        r = await client.post(CALLS, data=AUDIO_OFFER, headers={**SDP, "Host": host.format(port=port)})
        assert r.status == status


async def test_cross_origin_post_is_refused_before_a_model_starts():
    async with serving() as (client, world, port):
        for origin in ["http://evil.example", "null", f"https://localhost:{port}"]:
            r = await client.post(CALLS, data=AUDIO_OFFER, headers={**SDP, "Origin": origin})
            assert r.status == 403, origin
    assert world.calls == []


async def test_loopback_origin_is_allowed():
    async with serving() as (client, _, port):
        r = await client.post(CALLS, data=AUDIO_OFFER, headers={**SDP, "Origin": f"http://LOCALHOST:{port}"})
        assert r.status == 201


@asynccontextmanager
async def _bridge_bound_to_port_80():
    port = _free_port()
    app = server_mod.Bridge(_config(port), frozenset({80})).app()
    async with TestClient(TestServer(app, host="127.0.0.1", port=port)) as client:
        yield client


@pytest.mark.parametrize("host, status", [
    ("localhost", 200),
    ("localhost:80", 200),
    ("127.0.0.1:80", 200),
    ("[::1]:80", 200),
    ("localhost:8765", 421),
])
async def test_port_80_is_named_with_or_without_its_port(host: str, status: int):
    async with _bridge_bound_to_port_80() as client:
        assert (await client.get("/healthz", headers={"Host": host})).status == status


@pytest.mark.parametrize("origin, status", [
    ("http://localhost", 200),
    ("http://localhost:80", 200),
    ("HTTP://LOCALHOST:80", 200),
    ("https://localhost", 403),
    ("http://localhost:8765", 403),
])
async def test_origin_on_port_80_is_named_with_or_without_its_port(origin: str, status: int):
    async with _bridge_bound_to_port_80() as client:
        assert (await client.get("/healthz", headers={"Host": "localhost", "Origin": origin})).status == status


async def test_api_key_guards_everything_but_healthz():
    async with serving(api_key="s3cret") as (client, world, _):
        assert await (await client.get("/healthz")).json() == {"ok": True}
        for auth in [None, "Bearer nope", "s3cret"]:
            headers = {**SDP, "Authorization": auth} if auth else SDP
            assert (await client.post(CALLS, data=AUDIO_OFFER, headers=headers)).status == 401, auth
        assert world.calls == []
        r = await client.post(CALLS, data=AUDIO_OFFER, headers={**SDP, "Authorization": "Bearer s3cret"})
        assert r.status == 201


async def test_healthz_reveals_nothing_during_a_call():
    async with serving() as (client, world, _):
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201
        assert world.calls[0].ready
        assert await (await client.get("/healthz")).json() == {"ok": True}


async def test_wrong_content_type_gets_415():
    async with serving() as (client, world, _):
        r = await client.post(CALLS, data=AUDIO_OFFER, headers={"Content-Type": "text/plain"})
        assert r.status == 415
    assert world.calls == []


async def test_oversized_offer_gets_413_and_no_model():
    async with serving() as (client, world, _):
        r = await client.post(CALLS, data=b"a" * (MAX_SDP_BYTES + 1), headers=SDP)
        assert r.status == 413
    assert world.calls == []


@pytest.mark.parametrize("body", [
    b"",
    b"v=0\r\n",
    b"v=1\r\n",
    AUDIO_OFFER.replace("m=audio", "m=video").encode(),
    (AUDIO_OFFER + AUDIO_SECTION).encode(),
], ids=["empty", "no-media", "bad-version", "video", "two-audio"])
async def test_unusable_offer_is_refused_before_a_model_starts_and_frees_the_slot(body: bytes):
    async with serving() as (client, world, _):
        r = await client.post(CALLS, data=body, headers=SDP)
        assert r.status == 400
        assert await r.json() == {"error": {"message": "invalid SDP offer"}}
        assert not world.started.is_set()
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201


async def test_second_offer_gets_409_at_once_while_the_first_loads():
    async with serving() as (client, world, _):
        world.release.clear()
        first = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.started.wait(), 2)
        second = await asyncio.wait_for(client.post(CALLS, data=AUDIO_OFFER, headers=SDP), 2)
        assert second.status == 409
        assert "only one call at a time" in (await second.json())["error"]["message"]
        world.release.set()
        assert (await first).status == 201


async def test_offers_arriving_during_the_offer_check_get_409_and_no_second_check():
    async with serving() as (client, world, _):
        world.preflight_release.clear()
        first = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.preflight_started.wait(), 2)
        rivals = await asyncio.wait_for(
            asyncio.gather(*(client.post(CALLS, data=AUDIO_OFFER, headers=SDP) for _ in range(23))), 5)
        assert [r.status for r in rivals] == [409] * 23
        assert world.preflights == 1
        world.preflight_release.set()
        assert (await first).status == 201


async def test_cancelled_offer_check_frees_the_slot():
    async with serving() as (client, world, _):
        world.preflight_release.clear()
        first = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.preflight_started.wait(), 2)
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        await asyncio.wait_for(world.calls[0].closed.wait(), 2)
        world.preflight_release.set()
        assert (await asyncio.wait_for(client.post(CALLS, data=AUDIO_OFFER, headers=SDP), 2)).status == 201


async def test_timed_out_offer_check_gets_400_and_frees_the_slot():
    async def hang(_sdp):
        await asyncio.Event().wait()

    async with serving() as (client, world, _):
        with mock.patch.object(sdp, "PREFLIGHT_SECONDS", 0.05), mock.patch.object(sdp, "_answer", hang):
            r = await asyncio.wait_for(client.post(CALLS, data=AUDIO_OFFER, headers=SDP), 5)
        assert r.status == 400
        assert not world.started.is_set()
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201


async def test_request_cancelled_twice_during_setup_closes_once_and_logs_a_failed_close(caplog):
    loop = asyncio.get_running_loop()
    reports: list[dict] = []
    loop.set_exception_handler(lambda _loop, context: reports.append(context))
    async with serving() as (client, world, _):
        world.release.clear()
        world.close_release.clear()
        world.close_error = RuntimeError("close broke")
        first = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.started.wait(), 2)
        first.cancel()
        for _ in range(100):
            if world.calls and world.calls[0].closing:
                break
            await asyncio.sleep(0)
        assert world.calls[0].closing
        world.handler.cancel()
        world.close_release.set()
        world.release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        await asyncio.wait_for(world.calls[0].closed.wait(), 2)
        gc.collect()
        await asyncio.sleep(0)
        assert world.stops == 1
        assert not reports
        assert any("closing an abandoned call failed" in r.getMessage() and r.levelno == logging.ERROR
                   for r in caplog.records)
        world.close_error = None
        second = await asyncio.wait_for(client.post(CALLS, data=AUDIO_OFFER, headers=SDP), 2)
        assert second.status == 201
    loop.set_exception_handler(None)


async def test_failed_close_does_not_replace_the_setup_error():
    async with serving() as (client, world, _):
        world.start_error = BackendError("model file /private/model.gguf is missing")
        world.close_error = RuntimeError("close broke")
        r = await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)
        assert r.status == 503
        assert await r.json() == {"error": {"message": "model unavailable"}}


async def test_request_cancelled_twice_during_setup_still_frees_the_slot():
    async with serving() as (client, world, _):
        world.release.clear()
        world.close_release.clear()
        first = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.started.wait(), 2)
        first.cancel()
        for _ in range(100):
            if world.calls and world.calls[0].closing:
                break
            await asyncio.sleep(0)
        assert world.calls[0].closing
        first.cancel()
        world.close_release.set()
        world.release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await first
        second = await asyncio.wait_for(client.post(CALLS, data=AUDIO_OFFER, headers=SDP), 2)
        assert second.status == 201


async def test_model_failure_is_generic_and_frees_the_slot():
    async with serving() as (client, world, _):
        world.start_error = BackendError("model file /private/model.gguf is missing")
        r = await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)
        assert r.status == 503
        assert await r.json() == {"error": {"message": "model unavailable"}}
        world.start_error = None
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201


async def test_unexpected_setup_error_is_generic_and_frees_the_slot():
    async with serving() as (client, world, _):
        world.start_error = RuntimeError("internal detail at /private")
        r = await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)
        assert r.status == 500
        assert await r.json() == {"error": {"message": "call setup failed"}}
        world.start_error = None
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201


async def test_sideband_is_refused_until_the_answer_is_out():
    async with serving() as (client, world, _):
        world.release.clear()
        post = asyncio.ensure_future(client.post(CALLS, data=AUDIO_OFFER, headers=SDP))
        await asyncio.wait_for(world.started.wait(), 2)
        call_id = world.calls[0].id
        r = await client.get(SIDEBAND, params={"call_id": call_id})
        assert r.status == 404
        assert await r.json() == {"error": {"message": "call not ready"}}
        world.release.set()
        assert (await post).status == 201
        ws = await client.ws_connect(SIDEBAND, params={"call_id": call_id})
        await ws.close()


async def test_sideband_closes_on_a_message_over_the_cap():
    async with serving() as (client, world, _):
        assert (await client.post(CALLS, data=AUDIO_OFFER, headers=SDP)).status == 201
        ws = await client.ws_connect(SIDEBAND, params={"call_id": world.calls[0].id})
        # the server drops the socket on the oversized frame, possibly while the client is still writing it
        with contextlib.suppress(ConnectionError):
            await ws.send_str("x" * (MAX_WS_MESSAGE + 1))
        await asyncio.wait_for(ws.receive(), 5)
        assert ws.closed


async def test_access_log_does_not_record_the_sideband_url(caplog):
    caplog.set_level(logging.DEBUG)
    world = World()
    async with running(world) as (http, _):
        async with http.post(CALLS, data=AUDIO_OFFER, headers=SDP) as r:
            assert r.status == 201
        async with http.get(SIDEBAND, params={"call_id": world.calls[0].id}):
            pass
    assert not [r for r in caplog.records if r.name == "aiohttp.access"]
