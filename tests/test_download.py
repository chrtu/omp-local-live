import hashlib
import re
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omp_local_live import DownloadError, _download, _download_pinned
from omp_local_live.pins import PINS, Pin, pin_url

BODY = bytes(range(256)) * 4
UNUSED_URL = "http://127.0.0.1:1/never-contacted"


def pin_for(body: bytes) -> Pin:
    return Pin("0" * 40, hashlib.sha256(body).hexdigest(), len(body))


def body_responder(body: bytes, *, ignore_range=False, cut=None, ranges: list[str | None] | None = None):
    def respond(h):
        start = 0
        rng = h.headers.get("Range")
        if ranges is not None:
            ranges.append(rng)
        if rng and not ignore_range:
            start = int(rng.removeprefix("bytes=").split("-")[0])
            h.send_response(206)
            h.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            h.send_response(200)
        payload = body[start:]
        h.send_header("Content-Length", str(len(payload)))
        h.end_headers()
        h.wfile.write(payload if cut is None else payload[:cut])

    return respond


def redirect_responder(location: str):
    def respond(h):
        h.send_response(302)
        h.send_header("Location", location)
        h.send_header("Content-Length", "0")
        h.end_headers()

    return respond


@pytest.fixture
def serve():
    servers = []

    def start(respond) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                respond(self)

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            # HTTPServer's own bind looks up the host name, which stalls on GitHub's Macs: actions/runner-images#14409
            server_bind = socketserver.TCPServer.server_bind

        srv = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/model.gguf"

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_download_verifies_and_promotes_the_file(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    _download(serve(body_responder(BODY)), dest, pin_for(BODY))
    assert dest.read_bytes() == BODY
    assert not (tmp_path / "model.gguf.part").exists()


def test_truncated_body_stays_as_a_part_for_the_next_run(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    with pytest.raises(DownloadError, match="incomplete"):
        _download(serve(body_responder(BODY, cut=100)), dest, pin_for(BODY))
    assert not dest.exists()
    assert (tmp_path / "model.gguf.part").read_bytes() == BODY[:100]


def test_resume_appends_the_rest_from_the_part(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(BODY[:300])
    ranges: list[str | None] = []
    _download(serve(body_responder(BODY, ranges=ranges)), dest, pin_for(BODY))
    assert ranges == ["bytes=300-"]
    assert dest.read_bytes() == BODY


def test_server_ignoring_range_restarts_the_part_from_zero(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(BODY[:300])
    _download(serve(body_responder(BODY, ignore_range=True)), dest, pin_for(BODY))
    assert dest.read_bytes() == BODY



def test_body_longer_than_the_pin_is_cut_off_and_deleted(tmp_path, serve):
    def oversized(h):
        h.send_response(200)
        h.end_headers()
        h.wfile.write(b"x" * (10 * 1024 * 1024))

    dest = tmp_path / "model.gguf"
    with pytest.raises(DownloadError, match="more than the pin expects"):
        _download(serve(oversized), dest, Pin("0" * 40, "0" * 64, 1000))
    assert not (tmp_path / "model.gguf.part").exists()
    assert not dest.exists()


def test_resume_range_that_starts_elsewhere_deletes_the_part(tmp_path, serve):
    def wrong_offset(h):
        h.send_response(206)
        h.send_header("Content-Range", f"bytes 0-{len(BODY) - 1}/{len(BODY)}")
        h.send_header("Content-Length", str(len(BODY)))
        h.end_headers()
        h.wfile.write(BODY)

    dest = tmp_path / "model.gguf"
    (tmp_path / "model.gguf.part").write_bytes(BODY[:300])
    with pytest.raises(DownloadError, match="range does not match"):
        _download(serve(wrong_offset), dest, pin_for(BODY))
    assert not (tmp_path / "model.gguf.part").exists()
    assert not dest.exists()


def test_digest_mismatch_deletes_the_part_and_publishes_nothing(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    with pytest.raises(DownloadError, match="sha256"):
        _download(serve(body_responder(b"y" * len(BODY))), dest, pin_for(BODY))
    assert not dest.exists()
    assert not (tmp_path / "model.gguf.part").exists()


def test_concurrent_download_waits_for_the_first_and_fetches_nothing(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    cut = 100
    requests: list[str | None] = []
    first_bytes_sent = threading.Event()
    release = threading.Event()

    def paused(h):
        requests.append(h.headers.get("Range"))
        h.send_response(200)
        h.send_header("Content-Length", str(len(BODY)))
        h.end_headers()
        h.wfile.write(BODY[:cut])
        h.wfile.flush()
        first_bytes_sent.set()
        release.wait(10)
        h.wfile.write(BODY[cut:])

    url = serve(paused)
    pin = pin_for(BODY)
    errors: list[BaseException] = []

    def download():
        try:
            _download(url, dest, pin)
        except BaseException as e:
            errors.append(e)

    first = threading.Thread(target=download)
    first.start()
    assert first_bytes_sent.wait(10)
    second = threading.Thread(target=download)
    second.start()
    second.join(0.5)
    assert second.is_alive()
    release.set()
    first.join(10)
    second.join(10)
    assert errors == []
    assert requests == [None]
    assert dest.read_bytes() == BODY


def test_complete_part_is_verified_and_promoted_without_a_request(tmp_path):
    (tmp_path / "model.gguf.part").write_bytes(BODY)
    dest = tmp_path / "model.gguf"
    _download(UNUSED_URL, dest, pin_for(BODY))
    assert dest.read_bytes() == BODY


def test_existing_file_that_does_not_match_its_pin_is_an_error(tmp_path):
    dest = tmp_path / "model.gguf"
    dest.write_bytes(b"not the model")
    with pytest.raises(DownloadError, match="does not match its pin"):
        _download(UNUSED_URL, dest, pin_for(BODY))
    assert dest.read_bytes() == b"not the model"


def test_redirect_to_plain_http_is_refused(tmp_path, serve):
    dest = tmp_path / "model.gguf"
    with pytest.raises(DownloadError, match="refusing redirect to http://"):
        _download(serve(redirect_responder("http://127.0.0.1:1/elsewhere")), dest, pin_for(BODY))
    assert not dest.exists()


def test_file_without_a_pin_is_refused_before_any_request(tmp_path):
    with pytest.raises(DownloadError, match="no pin for LFM3-Audio-2B-Q5_K_M.gguf"):
        _download_pinned("LiquidAI/LFM3-Audio-2B-GGUF", "LFM3-Audio-2B-Q5_K_M.gguf", tmp_path / "model.gguf")


def test_every_pin_names_a_commit_a_digest_and_an_https_url():
    for (repo, name), pin in PINS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", pin.revision), (repo, name)
        assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256), (repo, name)
        assert pin_url(repo, name, pin).startswith("https://"), (repo, name)
