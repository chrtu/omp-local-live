from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from omp_local_live.backend import LLAMA_KEY_ENV
from omp_local_live.config import API_KEY_ENV, STATE_DIR_ENV

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tests" / ".cache"
METRICS = CACHE / "metrics.json"
# The llama-server key the test bridge uses (OMP_LOCAL_LIVE_LLAMA_API_KEY); transcribe() presents it too.
LLAMA_KEY = "omp-test-llama-key"


@pytest.fixture(autouse=True)
def isolated_state_dir(tmp_path, monkeypatch):
    """Every test reads and writes its overrides in its own tmp dir, never the owner's state dir. Subprocesses inherit it."""
    monkeypatch.setenv(STATE_DIR_ENV, str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def hermetic_config(tmp_path, monkeypatch):
    """The default config is a copy of the tracked config.toml in a dir of its own, so the owner's git-ignored
    config.local.toml never applies, and the owner's API key variables are unset. Tests that need an overlay
    point DEFAULT_CONFIG at their own files."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copyfile(ROOT / "config.toml", checkout / "config.toml")
    monkeypatch.setattr("omp_local_live.config.DEFAULT_CONFIG", checkout / "config.toml")
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    monkeypatch.delenv(LLAMA_KEY_ENV, raising=False)


def llama_pids() -> list[int]:
    """llama-server processes on this checkout's models, so a bridge started them; not others or the watchdog shell."""
    out = subprocess.run(["ps", "-axww", "-o", "pid=,args="], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        m = re.match(r"\s*(\d+)\s+(\S+)(.*)", line)
        if m and m.group(2).endswith("/llama-server") and f" -m {ROOT / 'models'}/" in m.group(3):
            pids.append(int(m.group(1)))
    return pids


_FINGERPRINT = "a=fingerprint:sha-256 " + ":".join(["AB"] * 32)
_ICE = ["a=ice-ufrag:ompF", "a=ice-pwd:ompTestPasswordOmpTest01", _FINGERPRINT, "a=setup:actpass"]
SESSION = "\r\n".join(["v=0", "o=- 1 1 IN IP4 127.0.0.1", "s=-", "t=0 0", ""])
AUDIO_SECTION = "\r\n".join([
    "m=audio 9 UDP/TLS/RTP/SAVPF 111", "c=IN IP4 0.0.0.0", "a=mid:0", "a=sendrecv", "a=rtcp-mux",
    "a=rtpmap:111 opus/48000/2", *_ICE, "",
])
DATACHANNEL_SECTION = "\r\n".join([
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel", "c=IN IP4 0.0.0.0", "a=mid:1", "a=sctp-port:5000",
    *_ICE, "",
])
AUDIO_OFFER = SESSION + AUDIO_SECTION
HOST_CANDIDATE = "a=candidate:1 1 udp 2130706431 192.0.2.10 54321 typ host\r\n"


def llama_url() -> str:
    """Base URL of the bridge's llama-server; healthz does not report it, so read the --port it was started with."""
    (pid,) = llama_pids()
    args = subprocess.run(["ps", "-ww", "-o", "args=", "-p", str(pid)], capture_output=True, text=True).stdout
    return f"http://127.0.0.1:{re.search(r'--port (\d+)', args).group(1)}"


def wait_no_llama(timeout: float) -> float | None:
    """Seconds until no bridge llama-server is left, or None after `timeout`."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if not llama_pids():
            return time.monotonic() - t0
        time.sleep(0.05)
    return None


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) / 1024 if out else 0.0


def footprint_mb(pid: int) -> float | None:
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", out)
    if not m:
        return None
    return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]


class MemorySampler:
    """Peak RSS of the bridge and its llama-server while a call runs."""

    def __init__(self, bridge_pid: int):
        self.bridge_pid = bridge_pid
        self.peak_llama = 0.0
        self.peak_bridge = 0.0
        self.footprint_llama: float | None = None
        self.footprint_bridge: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, *exc):
        self.__exit__(*exc)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_bridge = max(self.peak_bridge, rss_mb(self.bridge_pid))
            for pid in llama_pids():
                self.peak_llama = max(self.peak_llama, rss_mb(pid))
            self._stop.wait(0.2)

    def footprints(self) -> None:
        pids = llama_pids()
        if pids:
            self.footprint_llama = footprint_mb(pids[0])
        self.footprint_bridge = footprint_mb(self.bridge_pid)


def record(key: str, value) -> None:
    CACHE.mkdir(exist_ok=True)
    data = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    data[key] = value
    METRICS.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Bridge:
    def __init__(self):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}/v1"
        self.log_path = CACHE / f"bridge-{self.port}.log"
        self.state_dir = CACHE / f"bridge-state-{self.port}"
        self.proc: subprocess.Popen | None = None
        self.log = None

    def start(self) -> None:
        """Start the child and wait for /healthz. On failure the caller's `stop()` reaps whatever was started."""
        CACHE.mkdir(exist_ok=True)
        self.state_dir.mkdir(exist_ok=True)
        self.log = open(self.log_path, "wb")
        # --config skips the owner's config.local.toml; the bridge's own state (overrides, status) stays in this bridge's dir.
        env = {**os.environ, LLAMA_KEY_ENV: LLAMA_KEY, STATE_DIR_ENV: str(self.state_dir)}
        env.pop(API_KEY_ENV, None)
        self.proc = subprocess.Popen(
            [str(ROOT / ".venv" / "bin" / "omp-local-live"), "--config", str(ROOT / "config.toml"), "serve", "--port", str(self.port)],
            stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
        )
        deadline = time.monotonic() + 30
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=1).read()
                return
            except OSError:
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"bridge did not start, see {self.log_path}")
                time.sleep(0.1)

    def health(self) -> dict:
        return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=2).read())

    def stop(self, sig: int = signal.SIGTERM) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(sig)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log is not None:
            self.log.close()


@pytest.fixture(scope="module")
def bridge():
    assert not llama_pids(), "a bridge llama-server is already running; stop it before the tests"
    bridge = Bridge()
    try:
        bridge.start()
        yield bridge
    finally:
        bridge.stop()
    assert wait_no_llama(3) is not None


def pytest_sessionstart(session):
    if METRICS.exists() and not os.environ.get("KEEP_METRICS"):
        METRICS.unlink()
