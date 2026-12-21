"""Pinned download sources: commit revision, sha256 and size of each downloadable file.

Fetched 2026-12-21 (UTC). Hugging Face: `GET /api/models/<repo>/revision/main` for the commit and
`GET /api/models/<repo>/tree/<commit>?recursive=true` for each file (LFS oid is the sha256).
GitHub: `GET /repos/snakers4/silero-vad/commits/master` for the commit; the Silero file was downloaded
once at that commit and hashed; its git blob id matches the tree entry.

Refresh with the same calls, review the diff, then commit. A file not listed here is refused.
"""

from typing import NamedTuple


class Pin(NamedTuple):
    revision: str
    sha256: str
    size: int


_AUDIO = "LiquidAI/LFM3-Audio-2B-GGUF"
_AUDIO_REV = "16545e15b5d3a32fb419bc7a35a5874eff7ff830"
_OMNI = "LiquidAI/LFM3-Omni-2B-GGUF"
_OMNI_REV = "d508b88f08a5b4286f2d2805a6a8d69a0ff44c72"
SILERO_REPO = "snakers4/silero-vad"
SILERO_FILE = "src/silero_vad/data/silero_vad.onnx"

PINS: dict[tuple[str, str], Pin] = {
    (_AUDIO, "LFM3-Audio-2B-BF16.gguf"): Pin(_AUDIO_REV, "80948b38aa7b9c86c8afdc74ad785d73ed6929f8912212b6679d06858eaf3a15", 3466624544),
    (_AUDIO, "LFM3-Audio-2B-F16.gguf"): Pin(_AUDIO_REV, "aaac1e611220b38fb73da44118480acafab0c1076acd25a99088f35960b6f47d", 3466624544),
    (_AUDIO, "LFM3-Audio-2B-Q4_0.gguf"): Pin(_AUDIO_REV, "112e4acb79be79dcd8df5749495614817e51c064cd9ca576aead02b64b2b7584", 1049613856),
    (_AUDIO, "LFM3-Audio-2B-Q4_K_M.gguf"): Pin(_AUDIO_REV, "9a773289bd321ed879cd3a76545f6aca506e403851a45fb315420aee45625be2", 1099626016),
    (_AUDIO, "LFM3-Audio-2B-Q8_0.gguf"): Pin(_AUDIO_REV, "d4e36902ba8f0ee7b333596030a59d650f88ac76660b4d9ba5ff77c3c2258fc0", 1846236704),
    (_AUDIO, "mmproj-LFM3-Audio-2B-BF16.gguf"): Pin(_AUDIO_REV, "683b3648484cb5b0bf06185eac8be37b1a9bff03591360641248bd482119afc1", 570846400),
    (_AUDIO, "mmproj-LFM3-Audio-2B-F16.gguf"): Pin(_AUDIO_REV, "bd0fce0670c96e405a753f996701dee6568bc6a1318a80091d74fb58f7510d79", 570846400),
    (_AUDIO, "mmproj-LFM3-Audio-2B-Q4_0.gguf"): Pin(_AUDIO_REV, "d869f00a6b761c437d7c6dd1aeb46c394625fd4458df90d7585f1a070775d595", 179553536),
    (_AUDIO, "mmproj-LFM3-Audio-2B-Q4_K_M.gguf"): Pin(_AUDIO_REV, "1a3a895160aad17c1f52117a6ee4cea8e68988651ea5a33c5b990539e8eae81d", 172418048),
    (_AUDIO, "mmproj-LFM3-Audio-2B-Q8_0.gguf"): Pin(_AUDIO_REV, "2b6648b1fd48af16aa0877b0592b144d15070783673e038a379fdbc51d40e365", 303811840),
    (_OMNI, "LFM3-Omni-2B-BF16.gguf"): Pin(_OMNI_REV, "58a6d91f532e4685336ec90699d425f89f61bffa1b0bc685bf7ae9e09f72efff", 3466628608),
    (_OMNI, "LFM3-Omni-2B-F16.gguf"): Pin(_OMNI_REV, "9fde8072a7313d676591499d14ecf7f7ee2f1773cc9e4bdbdbeed4a87c5987f6", 3466628608),
    (_OMNI, "LFM3-Omni-2B-Q4_0.gguf"): Pin(_OMNI_REV, "6d2273a383b92dd7c5db0eb4c8dfeae13e805b485a6621c4b391ae179c2b5f28", 1049617920),
    (_OMNI, "LFM3-Omni-2B-Q4_K_M.gguf"): Pin(_OMNI_REV, "9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2", 1099630080),
    (_OMNI, "LFM3-Omni-2B-Q8_0.gguf"): Pin(_OMNI_REV, "59118f661eaacb93d204723d76355b53347f0940b508c11412f6290fd49158d4", 1846240768),
    (_OMNI, "mmproj-LFM3-Omni-2B-BF16.gguf"): Pin(_OMNI_REV, "76f31874557110106046f1ce94386fb9888889f0e046092f5fab66380a723b38", 949841248),
    (_OMNI, "mmproj-LFM3-Omni-2B-F16.gguf"): Pin(_OMNI_REV, "361bc95192c7d9156b566fcd4e48930363b78218e493fb1be607456bd51586e3", 949841248),
    (_OMNI, "mmproj-LFM3-Omni-2B-Q4_0.gguf"): Pin(_OMNI_REV, "c7341273f1757b33ccd9e6f8b17007eb81307d26c90d8c36c22efb45fd3d82eb", 270576544),
    (_OMNI, "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"): Pin(_OMNI_REV, "0a746c0794782a16d4456b230c2a0b5888a2d94a6677211edbed7d7a4177a39a", 291586720),
    (_OMNI, "mmproj-LFM3-Omni-2B-Q8_0.gguf"): Pin(_OMNI_REV, "8a25f9d1931244429de404fccacfb7fb933970a36aa5688d2f5069f29c6b27b1", 506842528),
    (SILERO_REPO, SILERO_FILE): Pin("446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", 2204103),
}


def pin_url(repo: str, name: str, pin: Pin) -> str:
    if repo == SILERO_REPO:
        return f"https://github.com/{repo}/raw/{pin.revision}/{name}"
    return f"https://huggingface.co/{repo}/resolve/{pin.revision}/{name}"
