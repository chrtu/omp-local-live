import asyncio

import pytest

from omp_local_live.audio import OUT_QUEUE_BYTES, OutboundTrack, TrackStopped


async def test_zero_byte_audio_neither_queues_nor_fires_its_start_callback():
    track = OutboundTrack()
    started: list[bool] = []

    await track.push(b"", on_start=lambda: started.append(True))
    assert not track.busy
    assert track._take(4) == b""

    assert started == []


async def test_start_callback_fires_when_its_audio_leaves_the_queue():
    track = OutboundTrack()
    started: list[bool] = []

    await track.push(b"\x01\x00", on_start=lambda: started.append(True))
    assert started == []

    assert track._take(2) == b"\x01\x00"
    assert started == [True]


async def test_a_chunk_is_queued_only_up_to_the_capacity_and_its_start_reported_once():
    track = OutboundTrack()
    started: list[bool] = []
    await track.push(bytes(OUT_QUEUE_BYTES - 2))
    waiting = asyncio.create_task(track.push(b"\x01\x02\x03\x04", on_start=lambda: started.append(True)))
    await asyncio.sleep(0)
    assert track._queued == OUT_QUEUE_BYTES
    assert not waiting.done()

    track._take(OUT_QUEUE_BYTES - 2)
    await asyncio.wait_for(waiting, 1)

    assert track._take(4) == b"\x01\x02\x03\x04"
    assert started == [True]


async def test_stopping_the_track_releases_a_producer_waiting_for_room():
    track = OutboundTrack()
    await track.push(bytes(OUT_QUEUE_BYTES))
    waiting = asyncio.create_task(track.push(b"\x01\x00"))
    await asyncio.sleep(0)

    track.stop()
    with pytest.raises(TrackStopped):
        await asyncio.wait_for(waiting, 1)

    assert track._queued == 0
    assert not track.busy


async def test_a_push_waits_while_the_queue_is_full_and_resumes_when_audio_leaves():
    track = OutboundTrack()
    await track.push(bytes(OUT_QUEUE_BYTES))
    waiting = asyncio.create_task(track.push(b"\x01\x00"))
    await asyncio.sleep(0)
    assert not waiting.done()

    track._take(2)
    await asyncio.wait_for(waiting, 1)

    assert track._take(OUT_QUEUE_BYTES)[-2:] == b"\x01\x00"
