"""Sarvam AI REST & Realtime WebSocket client (saaras:v4 STT, Translate, bulbul:v3 TTS)."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

SARVAM_LANG_MAP = {
    "en": "en-IN",
    "kn": "kn-IN",
    "hi": "hi-IN",
}

SCHEME_KEYTERMS = [
    "Airavata",
    "Bhagyalaxmi",
    "Vidyasiri",
    "Udyogini",
    "Ganga Kalyana",
    "Nekar Samman",
    "Prabhuddha",
    "Samruddhi",
    "Shrama Shakthi",
    "Unnati",
    "Thayi Bhagya",
    "Madilu",
    "Prerana",
    "Krushy Aranya",
    "KAPY",
    "Karnataka",
    "Seva Sindhu",
    "Bengaluru",
    "Mysuru",
    "Hubballi",
    "Mangaluru",
    "Belagavi",
    "Kalaburagi",
    "Tumakuru",
    "Pahani",
    "BPL",
    "SC",
    "ST",
    "OBC",
    "Minority",
]


def get_sarvam_key() -> str:
    """Read SARVAM_API_KEY from environment or .env so key updates take effect cleanly."""
    if ENV_PATH.exists():
        vals = dotenv_values(ENV_PATH)
        key = (vals.get("SARVAM_API_KEY") or "").strip()
        if key:
            return key
    return (os.environ.get("SARVAM_API_KEY") or "").strip()


class SarvamClient:
    """Wrapper around Sarvam AI REST APIs (saaras:v4, Translate, bulbul:v3) & Realtime STT WebSocket."""

    BASE_URL = "https://api.sarvam.ai"
    WS_STT_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=25.0)
        return self._client

    def is_configured(self) -> bool:
        return bool(get_sarvam_key())

    def _headers(self) -> dict[str, str]:
        key = get_sarvam_key()
        if not key:
            raise RuntimeError("SARVAM_API_KEY is missing in .env")
        return {"api-subscription-key": key}

    def realtime_ws_config(self, language: str = "en") -> tuple[str, dict[str, str]]:
        """Build Sarvam saaras:v4 Realtime WebSocket URL (stream_type=fast, linear16 16kHz, keyterms)."""
        lang_code = SARVAM_LANG_MAP.get(language, "en-IN")
        mode = "codemix" if language in ("kn", "hi") else "transcribe"
        params = urllib.parse.urlencode(
            {
                "language_code": lang_code,
                "model": "saaras:v4",
                "stream_type": "fast",
                "mode": mode,
                "encoding": "linear16",
                "sample_rate": "16000",
                "keyterms": json.dumps(SCHEME_KEYTERMS),
            }
        )
        key = get_sarvam_key()
        if not key:
            raise RuntimeError("SARVAM_API_KEY is missing in .env")
        return f"{self.WS_STT_URL}?{params}", {"Api-Subscription-Key": key}

    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str = "en",
        content_type: str = "audio/wav",
    ) -> dict[str, Any]:
        """Transcribe spoken audio using saaras:v4 with explicit language_code, mode, and keyterms."""
        lang_code = SARVAM_LANG_MAP.get(language, "en-IN")
        mode = "codemix" if language in ("kn", "hi") else "transcribe"
        client = self._get_client()

        data = {
            "language_code": lang_code,
            "model": "saaras:v4",
            "mode": mode,
            "keyterms": json.dumps(SCHEME_KEYTERMS),
        }

        resp: httpx.Response | None = None
        for attempt in range(3):
            resp = await client.post(
                f"{self.BASE_URL}/speech-to-text",
                headers=self._headers(),
                files={"file": (filename, audio_bytes, content_type)},
                data=data,
            )
            if resp.status_code == 429 and attempt < 2:
                await asyncio.sleep(0.5 * (2**attempt))
                continue
            if resp.status_code in (400, 422):
                # Retry cleanly without optional keyterms if payload rejects an option
                fallback_data = {
                    "language_code": lang_code,
                    "model": "saaras:v4",
                    "mode": mode,
                }
                resp = await client.post(
                    f"{self.BASE_URL}/speech-to-text",
                    headers=self._headers(),
                    files={"file": (filename, audio_bytes, content_type)},
                    data=fallback_data,
                )
            break

        assert resp is not None
        resp.raise_for_status()
        payload = resp.json()
        return {
            "transcript": (payload.get("transcript") or "").strip(),
            "language_code": payload.get("language_code") or lang_code,
            "provider": "sarvam_saaras_v4",
        }

    async def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> str:
        """Translate text between en, kn, and hi using Sarvam Translate."""
        if not text or source_lang == target_lang:
            return text
        src = SARVAM_LANG_MAP.get(source_lang, "auto")
        tgt = SARVAM_LANG_MAP.get(target_lang, "en-IN")
        chunks = [text[i : i + 1800] for i in range(0, len(text), 1800)]
        translated_parts: list[str] = []
        client = self._get_client()

        for chunk in chunks:
            body = {
                "input": chunk,
                "source_language_code": src,
                "target_language_code": tgt,
                "model": "sarvam-translate:v1",
            }
            resp = await client.post(
                f"{self.BASE_URL}/translate",
                headers={**self._headers(), "Content-Type": "application/json"},
                json=body,
            )
            if resp.status_code in (400, 422):
                body["model"] = "mayura:v1"
                resp = await client.post(
                    f"{self.BASE_URL}/translate",
                    headers={**self._headers(), "Content-Type": "application/json"},
                    json=body,
                )
            resp.raise_for_status()
            data = resp.json()
            translated_parts.append((data.get("translated_text") or chunk).strip())

        return " ".join(translated_parts).strip()

    async def text_to_speech(
        self,
        text: str,
        language: str = "en",
    ) -> dict[str, Any]:
        """Generate natural Indian-language speech (base64 WAV) via Sarvam bulbul:v3."""
        lang_code = SARVAM_LANG_MAP.get(language, "en-IN")
        clean = (text or "").strip()[:2400]
        if not clean:
            return {"audio_base64": "", "mime_type": "audio/wav", "provider": "sarvam"}

        client = self._get_client()
        headers = {**self._headers(), "Content-Type": "application/json"}
        body = {
            "text": clean,
            "target_language_code": lang_code,
            "model": "bulbul:v3",
        }
        resp = await client.post(
            f"{self.BASE_URL}/text-to-speech",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        data = resp.json()
        audios = data.get("audios") or []
        return {
            "audio_base64": audios[0] if audios else "",
            "mime_type": "audio/wav",
            "provider": "sarvam",
        }
