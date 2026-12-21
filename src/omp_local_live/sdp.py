"""Checks omp's SDP offer before any model starts: one audio section that aiortc can answer, plus at most one data channel."""

from __future__ import annotations

import asyncio

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.exceptions import OperationError
from aiortc.rtcdtlstransport import X509_DIGEST_ALGORITHMS
from aiortc.sdp import SessionDescription

MAX_SDP_BYTES = 65536
MAX_CANDIDATES = 64
PREFLIGHT_SECONDS = 2.0
_DIRECTION_LINES = frozenset(f"a={d}" for d in ("sendrecv", "sendonly", "recvonly", "inactive"))


class SdpError(ValueError):
    pass


async def check_offer(body: bytes) -> str:
    try:
        async with asyncio.timeout(PREFLIGHT_SECONDS):
            return await _check(body)
    except TimeoutError as e:
        raise SdpError("offer check timed out") from e


async def _check(body: bytes) -> str:
    try:
        sdp = body.decode("utf-8")
    except ValueError as e:
        raise SdpError("offer is not UTF-8") from e
    # Counted before parsing, so a candidate flood costs one scan and no negotiation.
    if sum(line.startswith("a=candidate") for line in sdp.splitlines()) > MAX_CANDIDATES:
        raise SdpError("offer carries too many ICE candidates")
    try:
        description = SessionDescription.parse(sdp)
    except ValueError as e:
        raise SdpError("offer does not parse") from e
    audio = [m for m in description.media if m.kind == "audio"]
    data = [m for m in description.media if m.kind == "application"]
    if len(audio) != 1 or len(data) > 1 or len(audio) + len(data) != len(description.media):
        raise SdpError("offer must have one audio section and at most one data channel section")
    if not audio[0].rtp.codecs:
        raise SdpError("audio section lists no codec")
    if data and "SCTP" not in data[0].profile:
        raise SdpError("data channel section is not WebRTC SCTP")
    if data and not data[0].sctp_port:
        raise SdpError("data channel section has no SCTP port")
    direction = audio[0].direction or _session_direction(sdp)
    if direction not in (None, "sendrecv"):
        raise SdpError(f"audio section is {direction}; the bridge needs sendrecv both ways")
    # aiortc only fails DTLS, after a model has started, when no fingerprint uses a supported digest.
    if any(not any(f.algorithm.lower() in X509_DIGEST_ALGORITHMS for f in m.dtls.fingerprints) for m in description.media):
        raise SdpError("a section has no fingerprint with a supported digest")
    answer = await _answer(_without_candidates(sdp))
    if next(m for m in answer.media if m.kind == "audio").port == 0:
        raise SdpError("aiortc rejects the audio section: no shared codec")
    return sdp


def _session_direction(sdp: str) -> str | None:
    """aiortc keeps only media-level directions; a session-level one applies to audio that has none."""
    session = sdp.partition("\nm=")[0].splitlines()
    return next((line[2:] for line in session if line in _DIRECTION_LINES), None)


def _without_candidates(sdp: str) -> str:
    """Candidates are the real peer's to resolve; the throwaway check must not wait on mDNS or the network."""
    return "".join(
        line for line in sdp.splitlines(keepends=True)
        if not line.startswith(("a=candidate", "a=end-of-candidates"))
    )


async def _answer(sdp: str) -> SessionDescription:
    """A throwaway negotiation, so aiortc's own checks (ICE credentials, RTCP mux, shared codecs) run before a model starts."""
    pc = RTCPeerConnection()
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        return SessionDescription.parse((await pc.createAnswer()).sdp)
    except (ValueError, OperationError) as e:
        raise SdpError(f"aiortc cannot answer the offer: {e}") from e
    finally:
        await pc.close()
