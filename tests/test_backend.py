import asyncio
import os
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from omp_local_live.backend import _WATCHDOG, BackendError, LlamaServer, _group_alive
from omp_local_live.config import BackendConfig

# Stands in for llama-server: answers /v1/models with the alias it was given, but only to the key in LLAMA_API_KEY.
# __MARKER__: exit 1 on the first launch (empty: never). __IDENT__: the id to report.
HTTP_CHILD = """
import http.server, json, os, socketserver, sys
args = sys.argv[1:]
alias = os.environ["LLAMA_ARG_ALIAS"]
port = int(args[args.index("--port") + 1])
key = os.environ["LLAMA_API_KEY"]
marker = "__MARKER__"
if marker and not os.path.exists(marker):
    open(marker, "w").close()
    sys.exit(1)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ident = __IDENT__
        body = json.dumps({"data": [{"id": ident}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
class Server(http.server.HTTPServer):
    # HTTPServer's own bind looks up the host name, which stalls on GitHub's Macs: actions/runner-images#14409
    server_bind = socketserver.TCPServer.server_bind
Server(("127.0.0.1", port), Handler).serve_forever()
"""


def _script(path, body: str):
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    path.chmod(0o755)
    return path


def _http_child(tmp_path, *, foreign: bool = False, marker: str = ""):
    ident = '"other"' if foreign else 'alias if self.headers.get("Authorization") == "Bearer " + key else None'
    text = HTTP_CHILD.replace("__IDENT__", ident).replace("__MARKER__", marker)
    return _script(tmp_path / "llama-server", text)


def _cfg(tmp_path, llama, *, load_timeout: float = 5, port: int = 0) -> BackendConfig:
    cfg = BackendConfig(
        llama_server=str(llama),
        models_dir=tmp_path / "models",
        log_file=tmp_path / "logs" / "llama-server.log",
        load_timeout=load_timeout,
        port=port,
    )
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_path.write_bytes(b"")
    cfg.mmproj_path.write_bytes(b"")
    return cfg


def test_log_dir_and_file_are_private_under_a_permissive_umask(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    cfg = _cfg(tmp_path, fake)

    old = os.umask(0o022)
    try:
        with pytest.raises(BackendError, match="exited with code 3"):
            asyncio.run(LlamaServer(cfg).start())
    finally:
        os.umask(old)

    assert stat.S_IMODE(cfg.log_file.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg.log_file.stat().st_mode) == 0o600


def test_watchdog_takes_down_the_whole_group_once_the_bridge_is_gone(tmp_path):
    ready = tmp_path / "ready"
    child = tmp_path / "child"
    # The helper starts before the trap, so it keeps the default TERM; the child ignores TERM, so only KILL stops it.
    child.write_text(f"#!/bin/sh\nsleep 1000 &\ntrap '' TERM\n: > '{ready}'\nwhile :; do sleep 1; done\n")
    child.chmod(0o755)
    bridge = subprocess.Popen(["sleep", "1000"])
    shell = None
    try:
        shell = subprocess.Popen(
            ["/bin/sh", "-c", _WATCHDOG, "watchdog", str(child)],
            env={**os.environ, "BRIDGE_PID": str(bridge.pid)},
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline, "child never armed its TERM trap"
            time.sleep(0.05)
        bridge.kill()
        bridge.wait()
        shell.wait(timeout=10)
        deadline = time.monotonic() + 5
        while _group_alive(shell.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _group_alive(shell.pid)
    finally:
        if bridge.poll() is None:
            bridge.kill()
            bridge.wait()
        if shell is not None and shell.poll() is None:
            os.killpg(shell.pid, signal.SIGKILL)
            shell.wait()


def test_a_group_left_with_only_zombies_counts_as_gone():
    child = subprocess.Popen(["/bin/sh", "-c", "exit 0"], start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not subprocess.run(["ps", "-o", "stat=", "-p", str(child.pid)], capture_output=True, text=True).stdout.startswith("Z"):
            assert time.monotonic() < deadline, "child never became a zombie"
            time.sleep(0.01)
        assert not _group_alive(child.pid)
    finally:
        child.wait()


async def test_the_spawn_alias_and_key_are_not_in_the_process_arguments(tmp_path):
    """Every user on the Mac can read arguments, and a server that knows the alias would pass for the child."""
    server = LlamaServer(_cfg(tmp_path, _http_child(tmp_path)))
    await server.start()
    try:
        args = subprocess.run(["ps", "-axww", "-o", "args="], capture_output=True, text=True).stdout
        assert str(tmp_path / "llama-server") in args
        assert server.alias not in args
        assert server.api_key not in args
    finally:
        await server.stop()


def test_ready_only_for_the_child_that_knows_the_spawn_alias_and_key(tmp_path):
    cfg = _cfg(tmp_path, _http_child(tmp_path))

    async def run():
        server = LlamaServer(cfg)
        await server.start()
        try:
            assert server.load_seconds is not None
        finally:
            await server.stop()

    asyncio.run(run())


def test_foreign_server_on_the_port_is_not_taken_for_the_child(tmp_path):
    cfg = _cfg(tmp_path, _http_child(tmp_path, foreign=True), load_timeout=2)

    with pytest.raises(BackendError, match="not ready after 2 s"):
        asyncio.run(LlamaServer(cfg).start())


def test_child_that_exits_before_ready_is_relaunched_on_a_new_port(tmp_path):
    marker = tmp_path / "first-launch"
    cfg = _cfg(tmp_path, _http_child(tmp_path, marker=str(marker)))

    async def run():
        server = LlamaServer(cfg)
        await server.start()
        try:
            assert marker.exists()
            assert server.load_seconds is not None
        finally:
            await server.stop()

    asyncio.run(run())


def test_fixed_port_held_by_another_socket_is_refused_before_launch(tmp_path):
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        cfg = _cfg(tmp_path, _http_child(tmp_path), port=port)
        with pytest.raises(BackendError, match=f"port {port} is in use"):
            asyncio.run(LlamaServer(cfg).start())


def test_cancelled_start_leaves_no_child_running(tmp_path):
    child = _script(tmp_path / "sleeper", "import time\ntime.sleep(1000)\n")
    cfg = _cfg(tmp_path, child)

    async def run():
        server = LlamaServer(cfg)
        task = asyncio.create_task(server.start())
        while server._spawning is None:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await server.stop()

    asyncio.run(run())
    ps = subprocess.run(["ps", "-axww", "-o", "args="], capture_output=True, text=True).stdout
    assert str(child) not in ps


async def test_child_gets_only_the_minimal_env_and_its_key(tmp_path, monkeypatch):
    dump = tmp_path / "env.txt"
    fake = _script(tmp_path / "llama-server", f'import os\nopen("{dump}", "w").write("\\n".join(os.environ))\n')
    monkeypatch.setenv("OMP_TEST_LEAK", "secret")
    server = LlamaServer(_cfg(tmp_path, fake, load_timeout=2))
    with pytest.raises(BackendError):
        await server.start()
    names = dump.read_text().split("\n")
    assert "OMP_TEST_LEAK" not in names
    assert "LLAMA_API_KEY" in names


async def test_override_key_from_the_bridge_env_is_the_key_the_child_must_present(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_LOCAL_LIVE_LLAMA_API_KEY", "fixed-test-key")
    server = LlamaServer(_cfg(tmp_path, _http_child(tmp_path)))
    await server.start()
    try:
        assert server.api_key == "fixed-test-key"
    finally:
        await server.stop()


async def test_without_the_override_each_spawn_gets_a_fresh_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OMP_LOCAL_LIVE_LLAMA_API_KEY", raising=False)
    fake = _http_child(tmp_path)
    keys = []
    for _ in range(2):
        server = LlamaServer(_cfg(tmp_path, fake))
        await server.start()
        keys.append(server.api_key)
        await server.stop()
    assert keys[0] != keys[1]


@pytest.mark.parametrize("key", ["has space", "two,keys", "k" * 129])
async def test_override_that_is_not_one_bounded_bearer_token_is_refused_before_launch(tmp_path, monkeypatch, key):
    monkeypatch.setenv("OMP_LOCAL_LIVE_LLAMA_API_KEY", key)
    server = LlamaServer(_cfg(tmp_path, _http_child(tmp_path)))
    with pytest.raises(BackendError, match="one Bearer token"):
        await server.start()
    assert server.proc is None


@pytest.mark.parametrize("flag", ["-v", "--verbose", "-lv=5", "--log-verbosity", "--verbosity=4"])
async def test_extra_args_that_raise_log_verbosity_are_refused_before_launch(tmp_path, flag):
    cfg = _cfg(tmp_path, _http_child(tmp_path))
    cfg.extra_args = [flag]
    server = LlamaServer(cfg)
    with pytest.raises(BackendError, match="log verbosity"):
        await server.start()
    assert server.proc is None


@pytest.mark.parametrize(
    "listing, expected",
    [
        ({"data": None}, False),
        ({"data": "NONCE"}, False),
        ({"data": [{"id": "audio", "aliases": "NONCE"}]}, False),
        ({"data": [{"id": "audio", "aliases": ["NONCE"]}]}, True),
    ],
)
async def test_model_listing_is_read_by_shape_and_matches_the_nonce_in_aliases(tmp_path, listing, expected):
    async def models(_request):
        return web.json_response(listing)

    app = web.Application()
    app.router.add_get("/v1/models", models)
    async with TestServer(app) as srv:
        server = LlamaServer(_cfg(tmp_path, tmp_path / "llama-server"))
        server.alias = "NONCE"
        server.port = srv.port
        async with aiohttp.ClientSession() as http:
            assert await server._serves_alias(http) is expected
