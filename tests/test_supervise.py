import asyncio

import pytest

from omp_local_live import _supervise


def test_an_error_raised_while_the_server_shuts_down_is_not_swallowed():
    async def server_that_fails_on_cancel():
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("shutdown failed")

    async def run():
        server = asyncio.create_task(server_that_fails_on_cancel())
        stop = asyncio.Event()
        await asyncio.sleep(0)
        stop.set()
        await _supervise(server, stop, "test")

    with pytest.raises(RuntimeError, match="shutdown failed"):
        asyncio.run(run())


def test_a_server_that_exits_cleanly_on_cancel_returns_without_error():
    async def server_that_stops_on_cancel():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return

    async def run():
        server = asyncio.create_task(server_that_stops_on_cancel())
        stop = asyncio.Event()
        await asyncio.sleep(0)
        stop.set()
        await _supervise(server, stop, "test")

    asyncio.run(run())
