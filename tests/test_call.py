import asyncio

import pytest

from omp_local_live.backend import BackendError
from omp_local_live.call import Call, CallClosed
from omp_local_live.config import Config


class FakeLlamaServer:
    def __init__(self):
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True


class SilentTrack:
    kind = "audio"

    async def recv(self):
        await asyncio.Event().wait()


async def test_unusable_vad_model_is_refused_before_llama_starts(tmp_path):
    cfg = Config()
    cfg.vad.model = tmp_path / "not-a-model.onnx"
    cfg.vad.model.write_bytes(b"garbage")
    call = Call(cfg)
    server = FakeLlamaServer()
    call.backend = server
    with pytest.raises(BackendError, match="VAD model unusable"):
        await call.start("v=0\r\n")
    assert not server.started


async def test_second_audio_track_closes_the_call():
    call = Call(Config())
    server = FakeLlamaServer()
    call.backend = server
    call._on_track(SilentTrack())
    call._on_track(SilentTrack())
    await asyncio.wait_for(call.closed.wait(), 5)
    assert server.stopped


async def test_start_after_close_is_refused_and_never_starts_the_model():
    call = Call(Config())
    server = FakeLlamaServer()
    call.backend = server
    await call.close("preflight lost the race")
    with pytest.raises(CallClosed):
        await call.start("v=0\r\n")
    assert not server.started


async def test_failing_outbound_stop_still_releases_the_backend_and_sets_closed():
    call = Call(Config())
    server = FakeLlamaServer()
    call.backend = server

    def broken_stop():
        raise RuntimeError("out stop")

    call.out.stop = broken_stop
    await asyncio.wait_for(call.close("hangup"), 5)
    assert server.stopped
    assert call.closed.is_set()


async def test_a_socket_close_cancelled_from_inside_does_not_leave_the_model_running():
    call = Call(Config())
    server = FakeLlamaServer()
    call.backend = server

    class BlockedSocket:
        closed = False

        async def close(self):
            raise asyncio.CancelledError  # aiohttp, when another waiter on the same blocked socket was cancelled

    call.ws = BlockedSocket()
    await asyncio.wait_for(call.close("hangup"), 5)
    assert server.stopped
    assert call.closed.is_set()


async def test_cancelled_closer_leaves_the_teardown_to_finish():
    call = Call(Config())
    server = FakeLlamaServer()
    call.backend = server
    gate = asyncio.Event()

    class SlowConversation:
        async def close(self):
            await gate.wait()

    call.conversation = SlowConversation()
    closer = asyncio.create_task(call.close("hangup"))
    await asyncio.sleep(0)
    closer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closer
    gate.set()
    await asyncio.wait_for(call.closed.wait(), 5)
    assert server.stopped


async def test_failed_task_that_finishes_as_close_starts_is_still_logged(caplog):
    call = Call(Config())
    call.backend = FakeLlamaServer()

    async def reader():
        raise RuntimeError("reader broke")

    call._spawn(reader(), "reader")
    await asyncio.sleep(0)
    await call.close("hangup")
    assert "reader failed" in caplog.text
