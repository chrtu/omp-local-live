"""Local backend for omp's /live voice mode: speech to text for your words, text to speech for omp's answers."""

from __future__ import annotations

import argparse
import asyncio
import atexit
import contextlib
import ctypes
import dataclasses
import fcntl
import hashlib
import http.client
import logging
import os
import re
import shutil
import signal
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .backend import kill_all_sync
from .config import Config, ConfigError, build_with, load_config, read_overrides, state_dir
from .pins import PINS, SILERO_FILE, SILERO_REPO, Pin, pin_url

DOWNLOAD_TIMEOUT_S = 30
_CHUNK = 1 << 20
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+)")


class DownloadError(Exception):
    """A download that cannot be completed or verified; the message names the file."""


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise DownloadError(f"refusing redirect to {newurl}: only https is followed")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsRedirects)


def launchd_sockets(name: str = "Listeners") -> list[socket.socket]:
    """Sockets launchd opened for this job (the plist's Sockets key), for socket activation."""
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    fds = ctypes.POINTER(ctypes.c_int)()
    count = ctypes.c_size_t()
    err = libc.launch_activate_socket(name.encode(), ctypes.byref(fds), ctypes.byref(count))
    if err:
        raise OSError(err, f"launch_activate_socket: {os.strerror(err)} (not started by launchd?)")
    try:
        return [socket.socket(fileno=fds[i]) for i in range(count.value)]
    finally:
        libc.free(fds)


def _verify(path: Path, pin: Pin) -> bool:
    if path.stat().st_size != pin.size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == pin.sha256


@contextlib.contextmanager
def _exclusive(dest: Path):
    """Holds an flock on a lock file beside dest, so concurrent downloads of dest run one after another."""
    with dest.with_name(dest.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _download(url: str, dest: Path, pin: Pin) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(dest):
        if dest.exists():
            if not _verify(dest, pin):
                raise DownloadError(f"{dest} does not match its pin; move or delete it to fetch again")
            print(f"ok        {dest}")
            return
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have < pin.size:
            _fetch(url, part, have, pin)
        size = part.stat().st_size
        if size < pin.size:
            raise DownloadError(f"{part.name} is incomplete ({size} of {pin.size} bytes); run download again to resume")
        if not _verify(part, pin):
            part.unlink()
            raise DownloadError(f"{dest.name}: size or sha256 does not match the pin; partial file deleted")
        part.rename(dest)
        print(f"ok        {dest}")


def _fetch(url: str, part: Path, have: int, pin: Pin) -> None:
    """Append the rest of url to part. A short body is left in place for the next run to resume."""
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        r = _OPENER.open(urllib.request.Request(url, headers=headers), timeout=DOWNLOAD_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        raise DownloadError(f"{url}: HTTP {e.code}") from e
    except OSError as e:
        raise DownloadError(f"{url}: {e}") from e
    try:
        with r:
            if r.status == 206:
                m = _CONTENT_RANGE.fullmatch(r.headers.get("Content-Range") or "")
                if m is None or int(m[1]) != have or int(m[2]) != pin.size:
                    part.unlink(missing_ok=True)
                    raise DownloadError(f"{url}: server's range does not match the pinned file; partial file deleted")
                start, mode = have, "ab"
            elif r.status == 200:
                start, mode = 0, "wb"
            else:
                raise DownloadError(f"{url}: unexpected HTTP {r.status}")
            length = r.headers.get("Content-Length")
            if length is not None and int(length) != pin.size - start:
                raise DownloadError(f"{url}: server sends {length} bytes, the pin expects {pin.size - start}")
            done = start
            with part.open(mode) as f:
                while done < pin.size and (chunk := r.read(min(_CHUNK, pin.size - done))):
                    f.write(chunk)
                    done += len(chunk)
                    print(f"\r{done / 1e6:8.1f}/{pin.size / 1e6:.1f} MB  {part.name}", end="", flush=True)
            if r.read(1):
                part.unlink(missing_ok=True)
                raise DownloadError(f"{url}: body is more than the pin expects; partial file deleted")
    except (OSError, http.client.HTTPException) as e:
        raise DownloadError(f"{url}: {e}; partial file kept, run download again to resume") from e
    print()


def _download_pinned(repo: str, name: str, dest: Path) -> None:
    pin = PINS.get((repo, name))
    if pin is None:
        raise DownloadError(f"no pin for {name} in {repo}; add its revision, sha256 and size to pins.py")
    _download(pin_url(repo, name, pin), dest, pin)


def cmd_download(args) -> None:
    cfg = load_config(args.config)
    repos = [cfg.backend.model]
    if args.all:
        repos = ["LiquidAI/LFM3-Omni-2B-GGUF", "LiquidAI/LFM3-Audio-2B-GGUF"]
    for repo in repos:
        b = dataclasses.replace(cfg.backend, model=repo)
        for name in (b.model_file, b.mmproj_file):
            _download_pinned(repo, name, b.model_dir / name)
    _download_pinned(SILERO_REPO, SILERO_FILE, cfg.vad.model)


async def _supervise(server: asyncio.Task, stop: asyncio.Event, listener: str) -> None:
    stopper = asyncio.create_task(stop.wait())
    await asyncio.wait({server, stopper}, return_when=asyncio.FIRST_COMPLETED)
    stopper.cancel()
    if not server.done():
        server.cancel()
        try:
            await server
        except asyncio.CancelledError:
            pass
    elif (err := server.exception()) is not None:
        if not isinstance(err, OSError):
            raise err
        sys.exit(f"omp-local-live: cannot listen on {listener}: {err.strerror or err}")


def cmd_serve(args) -> None:
    cli: dict = {"server": {}, "backend": {}}
    if args.port is not None:
        cli["server"]["port"] = args.port
    if args.model is not None:
        cli["backend"]["model"] = args.model
    cfg = load_config(args.config, cli=cli)
    llama_server = shutil.which(cfg.backend.llama_server)
    if llama_server is None:
        raise ConfigError(f"backend.llama_server {cfg.backend.llama_server!r} is not an executable on PATH")
    cfg.backend.llama_server = llama_server
    state = state_dir()

    def load() -> tuple[Config, int]:
        overrides = read_overrides(state)
        candidate = build_with(args.config, cli=cli, overrides=overrides)
        candidate.backend.llama_server = llama_server
        return candidate, overrides.revision

    logging.basicConfig(level=cfg.server.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("aiortc").setLevel(logging.WARNING)
    atexit.register(kill_all_sync)
    try:
        sockets = launchd_sockets() if args.launchd else None
    except OSError as e:
        sys.exit(str(e))
    from .server import ConfigSource, run

    async def main() -> None:
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(sig, stop.set)
        server = asyncio.create_task(run(cfg, sockets, args.idle_exit if args.launchd else None, ConfigSource(load, state)))
        listener = "launchd sockets" if sockets else f"{cfg.server.host}:{cfg.server.port}"
        await _supervise(server, stop, listener)

    asyncio.run(main())


def cmd_endpoint(args) -> None:
    cfg = load_config(args.config)
    host = "127.0.0.1" if args.launchd else cfg.server.host
    if ":" in host:
        host = f"[{host}]"
    print(f"http://{host}:{cfg.server.port}{cfg.server.base_path}")


def cmd_mcp(args) -> None:
    try:
        from .mcp_server import run_stdio
    except ImportError as e:
        if (e.name or "").split(".")[0] not in ("mcp", "jsonschema"):
            raise
        sys.exit("omp-local-live: the mcp subcommand needs the mcp extra; run `uv sync --extra mcp` in the checkout\n")
    run_stdio(args.config)


def main() -> None:
    parser = argparse.ArgumentParser(prog="omp-local-live", description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="config file; without it, the project's config.toml with config.local.toml over it",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the bridge")
    serve.add_argument("--launchd", action="store_true", help="take the listening socket from launchd")
    serve.add_argument("--idle-exit", type=float, default=60.0, help="with --launchd: exit after this many idle seconds")
    serve.add_argument("--port", type=int, help="override server.port")
    serve.add_argument("--model", help="override backend.model, e.g. LiquidAI/LFM3-Omni-2B-GGUF")
    serve.set_defaults(func=cmd_serve)
    download = sub.add_parser("download", help="fetch the configured model and the VAD")
    download.add_argument("--all", action="store_true", help="fetch both LFM3-Omni-2B and LFM3-Audio-2B")
    download.set_defaults(func=cmd_download)
    endpoint = sub.add_parser("endpoint", help="print the URL for omp's live.endpoint")
    endpoint.add_argument("--launchd", action="store_true", help="print the launchd socket address, always 127.0.0.1")
    endpoint.set_defaults(func=cmd_endpoint)
    mcp = sub.add_parser("mcp", help="run the MCP configuration server over stdio (needs the mcp extra)")
    mcp.set_defaults(func=cmd_mcp)
    args = parser.parse_args()
    try:
        args.func(args)
    except ConfigError as e:
        parser.exit(2, f"omp-local-live: {e}\n")
    except DownloadError as e:
        parser.exit(1, f"omp-local-live: {e}\n")


if __name__ == "__main__":
    sys.exit(main())
