"""Clients for the two llama-server endpoints the bridge uses: speech to text and text to speech."""

from __future__ import annotations

import io
import json
import wave
from collections.abc import AsyncGenerator

import aiohttp

INPUT_RATE = 16000


def _wav(pcm16: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(INPUT_RATE)
        w.writeframes(pcm16)
    return buf.getvalue()


class LlamaHttp:
    def __init__(self, http: aiohttp.ClientSession, base_url: str, api_key: str):
        self.http = http
        self.base = base_url
        self.headers = {"Authorization": f"Bearer {api_key}"}

    async def transcribe(self, pcm16: bytes) -> str:
        """The transcript of one utterance (16 kHz mono PCM16); the language is detected by the model."""
        form = aiohttp.FormData()
        form.add_field("file", _wav(pcm16), filename="utterance.wav", content_type="audio/wav")
        form.add_field("model", "asr")
        async with self.http.post(f"{self.base}/v1/audio/transcriptions", data=form, headers=self.headers) as r:
            r.raise_for_status()
            return json.loads(await r.read()).get("text", "").strip()

    async def tts(self, text: str, lang: str, voice: str) -> AsyncGenerator[bytes, None]:
        """Streams 24 kHz PCM16 speech for `text`."""
        body = {"input": text, "lang": lang, "voice": voice, "stream": True, "response_format": "pcm16"}
        carry = b""
        async with self.http.post(f"{self.base}/tts", json=body, headers=self.headers) as r:
            r.raise_for_status()
            async for chunk in r.content.iter_any():
                chunk = carry + chunk
                cut = len(chunk) & ~1
                carry = chunk[cut:]
                if cut:
                    yield chunk[:cut]
