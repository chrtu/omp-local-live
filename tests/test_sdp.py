"""SDP offer checks: one audio section aiortc can answer, plus at most one data channel, so a refused offer never starts a model."""

import asyncio

import pytest
from aioice import ice

from conftest import AUDIO_OFFER, AUDIO_SECTION, DATACHANNEL_SECTION, HOST_CANDIDATE, SESSION
from omp_local_live import sdp
from omp_local_live.sdp import MAX_CANDIDATES, SdpError, check_offer


async def test_audio_only_offer_is_accepted():
    assert await check_offer(AUDIO_OFFER.encode()) == AUDIO_OFFER


async def test_offer_candidates_are_returned_for_the_real_peer():
    offer = AUDIO_OFFER + HOST_CANDIDATE
    assert await check_offer(offer.encode()) == offer


async def test_mdns_candidate_is_checked_without_waiting_for_the_resolver(monkeypatch):
    async def never_resolves(*_args):
        await asyncio.sleep(60)

    monkeypatch.setattr(ice, "get_or_create_mdns_protocol", never_resolves)
    offer = AUDIO_OFFER + "a=candidate:2 1 udp 2130706431 7a1f7c4e-6b9e.local 54322 typ host\r\n"
    assert await asyncio.wait_for(check_offer(offer.encode()), 1) == offer


async def test_candidate_flood_is_refused():
    flood = "".join(f"a=candidate:{i} 1 udp 2130706431 192.0.2.1 {10000 + i} typ host\r\n" for i in range(MAX_CANDIDATES + 1))
    with pytest.raises(SdpError):
        await check_offer((AUDIO_OFFER + flood).encode())


async def test_offer_check_is_time_bounded(monkeypatch):
    async def hang(_sdp):
        await asyncio.Event().wait()

    monkeypatch.setattr(sdp, "PREFLIGHT_SECONDS", 0.05)
    monkeypatch.setattr(sdp, "_answer", hang)
    with pytest.raises(SdpError):
        await check_offer(AUDIO_OFFER.encode())


async def test_audio_plus_datachannel_offer_is_accepted():
    offer = AUDIO_OFFER + DATACHANNEL_SECTION
    assert await check_offer(offer.encode()) == offer


@pytest.mark.parametrize("body", [
    b"",
    b"v=0\r\n",
    b"v=1\r\n",
    b"\xff\xfe",
    AUDIO_OFFER.replace("m=audio", "m=video").encode(),
    (AUDIO_OFFER + DATACHANNEL_SECTION.replace("application", "video")).encode(),
    (AUDIO_OFFER + AUDIO_SECTION).encode(),
    (AUDIO_OFFER + DATACHANNEL_SECTION + DATACHANNEL_SECTION.replace("mid:1", "mid:2")).encode(),
    (SESSION + DATACHANNEL_SECTION).encode(),
    (AUDIO_OFFER + DATACHANNEL_SECTION.replace("UDP/DTLS/SCTP", "TCP/TLS")).encode(),
    AUDIO_OFFER.replace("a=rtpmap:111 opus/48000/2\r\n", "").encode(),
    AUDIO_OFFER.replace("m=audio 9", "m=audio 0").encode(),
    AUDIO_OFFER.replace("a=ice-ufrag:ompF\r\n", "").encode(),
    AUDIO_OFFER.replace("a=rtcp-mux\r\n", "").encode(),
    AUDIO_OFFER.replace("a=fingerprint:sha-256", "a=fingerprint:md5").encode(),
    (AUDIO_OFFER + "a=candidate:1 1 udp\r\n").encode(),
    (AUDIO_OFFER + DATACHANNEL_SECTION.replace("a=sctp-port:5000\r\n", "")).encode(),
    AUDIO_OFFER.replace("a=sendrecv", "a=inactive").encode(),
    AUDIO_OFFER.replace("a=sendrecv", "a=sendonly").encode(),
    AUDIO_OFFER.replace("a=sendrecv", "a=recvonly").encode(),
    (SESSION + "a=inactive\r\n" + AUDIO_SECTION.replace("a=sendrecv\r\n", "")).encode(),
], ids=[
    "empty", "no-media", "bad-version", "not-utf8", "video", "video-plus-audio", "two-audio",
    "two-datachannels", "datachannel-only", "non-sctp-datachannel", "no-codec", "audio-port-zero",
    "no-ice-ufrag", "no-rtcp-mux", "no-supported-fingerprint", "bad-candidate",
    "no-sctp-port", "audio-inactive", "audio-sendonly", "audio-recvonly", "session-inactive",
])
async def test_offer_is_refused(body: bytes):
    with pytest.raises(SdpError):
        await check_offer(body)
