"""Groq Whisper API client (whisper-large-v3) for fast, accurate multilingual STT."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

SILENCE_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "you",
    "you.",
    "bye",
    "bye.",
    ".",
    "..",
    "...",
}


def get_groq_key() -> str:
    """Read GROQ_API_KEY from .env or environment so key updates take effect immediately."""
    if ENV_PATH.exists():
        vals = dotenv_values(ENV_PATH)
        key = (vals.get("GROQ_API_KEY") or "").strip()
        if key:
            return key
    return (os.environ.get("GROQ_API_KEY") or "").strip()


class GroqClient:
    """Async client for Groq's OpenAI-compatible whisper-large-v3 STT endpoint."""

    BASE_URL = "https://api.groq.com/openai/v1"
    MODEL = "whisper-large-v3"

    def is_configured(self) -> bool:
        return bool(get_groq_key())

    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "voice.wav",
        language: str = "en",
        content_type: str = "audio/wav",
    ) -> dict[str, Any]:
        """Transcribe audio bytes via Groq whisper-large-v3 (supports en, kn, and hi cleanly)."""
        key = get_groq_key()
        if not key:
            raise RuntimeError("GROQ_API_KEY is missing in .env")

        lang_code = language if language in ("en", "kn", "hi") else "en"
        data: dict[str, str] = {
            "model": self.MODEL,
            "language": lang_code,
            "response_format": "verbose_json",
            "temperature": "0",
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {key}"},
                data=data,
                files={"file": (filename or "voice.wav", audio_bytes, content_type or "audio/wav")},
            )
            resp.raise_for_status()
            payload = resp.json()

        transcript = (payload.get("text") or "").strip()
        segments = payload.get("segments") or []
        if segments and all(float(s.get("no_speech_prob", 0.0)) > 0.78 for s in segments):
            transcript = ""
        elif transcript.lower() in SILENCE_HALLUCINATIONS:
            transcript = ""

        return {
            "transcript": transcript,
            "language_code": lang_code,
            "provider": "groq_whisper_large_v3",
        }
