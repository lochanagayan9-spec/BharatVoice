"""Sarvam AI REST client for Speech-to-Text, Translation, and Text-to-Speech."""

from __future__ import annotations

import os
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


def get_sarvam_key() -> str:
    """Read SARVAM_API_KEY from environment or .env so key updates take effect cleanly."""
    if ENV_PATH.exists():
        vals = dotenv_values(ENV_PATH)
        key = (vals.get("SARVAM_API_KEY") or "").strip()
        if key:
            return key
    return (os.environ.get("SARVAM_API_KEY") or "").strip()


class SarvamClient:
    """Wrapper around Sarvam AI REST APIs (STT, Translate, TTS)."""

    BASE_URL = "https://api.sarvam.ai"

    def is_configured(self) -> bool:
        return bool(get_sarvam_key())

    def _headers(self) -> dict[str, str]:
        key = get_sarvam_key()
        if not key:
            raise RuntimeError("SARVAM_API_KEY is missing in .env")
        return {"api-subscription-key": key}

    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "en",
        content_type: str = "audio/webm",
    ) -> dict[str, Any]:
        """Transcribe spoken audio in English, Kannada, or Hindi."""
        lang_code = SARVAM_LANG_MAP.get(language, "unknown")
        async with httpx.AsyncClient(timeout=30.0) as client:
            files = {"file": (filename, audio_bytes, content_type)}
            data = {"language_code": lang_code, "model": "saarika:v2.5"}
            resp = await client.post(
                f"{self.BASE_URL}/speech-to-text",
                headers=self._headers(),
                files=files,
                data=data,
            )
            if resp.status_code == 400 or resp.status_code == 422:
                # Retry with default server model if model tag changes
                resp = await client.post(
                    f"{self.BASE_URL}/speech-to-text",
                    headers=self._headers(),
                    files={"file": (filename, audio_bytes, content_type)},
                    data={"language_code": lang_code},
                )
            resp.raise_for_status()
            payload = resp.json()
            return {
                "transcript": (payload.get("transcript") or "").strip(),
                "language_code": payload.get("language_code") or lang_code,
                "provider": "sarvam",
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

        async with httpx.AsyncClient(timeout=30.0) as client:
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
        """Generate natural Indian-language speech (base64 WAV) via Sarvam Bulbul TTS."""
        lang_code = SARVAM_LANG_MAP.get(language, "en-IN")
        clean = (text or "").strip()[:2400]
        if not clean:
            return {"audio_base64": "", "mime_type": "audio/wav", "provider": "sarvam"}

        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = {**self._headers(), "Content-Type": "application/json"}
            # Primary payload format for Bulbul v2/v3
            payload_variants = [
                {
                    "text": clean,
                    "target_language_code": lang_code,
                    "model": "bulbul:v3",
                },
                {
                    "text": clean,
                    "language_code": lang_code,
                    "model": "bulbul:v4-flash",
                },
                {
                    "inputs": [clean],
                    "target_language_code": lang_code,
                    "model": "bulbul:v2",
                },
            ]
            last_resp: httpx.Response | None = None
            for body in payload_variants:
                resp = await client.post(
                    f"{self.BASE_URL}/text-to-speech",
                    headers=headers,
                    json=body,
                )
                last_resp = resp
                if resp.status_code < 400:
                    data = resp.json()
                    audios = data.get("audios") or []
                    return {
                        "audio_base64": audios[0] if audios else "",
                        "mime_type": "audio/wav",
                        "provider": "sarvam",
                    }
                if resp.status_code not in (400, 422):
                    resp.raise_for_status()

            if last_resp is not None:
                last_resp.raise_for_status()
            return {"audio_base64": "", "mime_type": "audio/wav", "provider": "sarvam"}
