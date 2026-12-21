"""Text to speech behind one interface: the conversation speaks through a `TtsBackend`, and the configured default
profile picks which backend that is."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Protocol

from .backend import BackendError
from .config import Config
from .llama import LlamaHttp


class TtsBackend(Protocol):
    def speak(self, text: str, lang: str, voice: str | None = None) -> AsyncGenerator[bytes, None]:
        """Streams 24 kHz mono PCM16 for `text` in `lang` ("de" or "en"). Closing the generator ends the synthesis.

        `voice` is omp's choice; a backend with voices of its own ignores it.
        """


class LfmTts:
    """Speech from the LFM3 model on the llama-server that also transcribes."""

    def __init__(self, llama: LlamaHttp, default_voice: str):
        self.llama = llama
        self.default_voice = default_voice

    def speak(self, text: str, lang: str, voice: str | None = None) -> AsyncGenerator[bytes, None]:
        return self.llama.tts(text, lang, voice or self.default_voice)


def check_default_backend(cfg: Config) -> None:
    """Refuses a default profile whose backend this release cannot run, before any model starts."""
    name = cfg.tts.default
    backend = cfg.tts.profiles[name].backend
    if backend != "lfm3":
        raise BackendError(
            f"tts.default {name!r} selects backend {backend!r}, which is not available in this release; "
            'set tts.default = "lfm3" (the LFM3 alternative)'
        )


def make_tts(cfg: Config, llama: LlamaHttp) -> TtsBackend:
    check_default_backend(cfg)
    return LfmTts(llama, cfg.tts.profiles[cfg.tts.default].voice or cfg.conversation.voice)
