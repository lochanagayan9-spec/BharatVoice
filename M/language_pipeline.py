"""Unified speech & translation pipeline routing Sarvam AI, Bhashini, and IndicTrans2+Faster-Whisper+Edge-TTS fallback."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from M.bhashini_client import BhashiniClient
from M.groq_client import GroqClient
from M.indiclid_service import IndicLIDService
from M.local_fallback import LocalFallbackStack
from M.sarvam_client import SarvamClient, get_sarvam_key

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

ROMAN_KN_GLOSSARY = {
    "nanna": "my",
    "nanage": "to me",
    "naanu": "i",
    "nanu": "i",
    "vayassu": "age",
    "aadaya": "income",
    "aadaaya": "income",
    "yava": "which",
    "yaava": "which",
    "yojana": "scheme",
    "yojane": "scheme",
    "sigutte": "eligible get",
    "sigutta": "eligible get",
    "arji": "apply application",
    "hege": "how",
    "daakhale": "documents",
    "daakhalegalu": "documents",
    "dakhalegalu": "documents",
    "raitha": "farmer",
    "vidyarthi": "student",
    "mahile": "woman female",
    "kelasa": "job work",
    "kelsa": "job work",
    "uddime": "business",
    "sala": "loan",
    "vidyasiri": "vidyasiri",
    "bhagyalaxmi": "bhagyalaxmi",
    "airavata": "airavata",
    "udyogini": "udyogini",
}


class LanguagePipeline:
    """Coordinates IndicLID + Sarvam/Bhashini primary + IndicTrans2/Faster-Whisper/Edge-TTS fallback."""

    def __init__(self) -> None:
        self.lid = IndicLIDService()
        self.groq = GroqClient()
        self.sarvam = SarvamClient()
        self.bhashini = BhashiniClient()
        self.local_stack = LocalFallbackStack()
        self._sarvam_exhausted_key: str | None = None
        self._translation_cache: dict[tuple[str, str, str], str] = {}
        self._tts_mem_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._tts_cache_dir = Path(__file__).resolve().parent / "tts_cache"

    @property
    def _sarvam_quota_exhausted(self) -> bool:
        key = get_sarvam_key()
        return bool(key) and self._sarvam_exhausted_key == key

    @_sarvam_quota_exhausted.setter
    def _sarvam_quota_exhausted(self, value: bool) -> None:
        self._sarvam_exhausted_key = get_sarvam_key() if value else None

    async def probe_sarvam_quota(self) -> None:
        """Check once at startup only if SPEECH_PROVIDER=sarvam so non-API builds never call Sarvam."""
        if self.active_provider() != "sarvam" or self._sarvam_quota_exhausted:
            return
        try:
            await self.sarvam.translate("hello", "en", "hi")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 402, 403, 429):
                self._sarvam_quota_exhausted = True
        except Exception:
            pass

    def active_provider(self) -> str:
        vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
        preferred = (
            vals.get("SPEECH_PROVIDER") or os.environ.get("SPEECH_PROVIDER") or "local"
        ).strip().lower()
        if preferred == "groq":
            return "groq" if self.groq.is_configured() else "local_free_stack"
        if preferred in ("local", "local_free_stack", "free", "none", ""):
            return "local_free_stack"
        if preferred == "bhashini" and self.bhashini.is_configured():
            return "bhashini"
        if preferred == "sarvam" and self.sarvam.is_configured() and not self._sarvam_quota_exhausted:
            return "sarvam"
        if self.bhashini.is_configured():
            return "bhashini"
        return "local_free_stack"

    def provider_status(self) -> dict[str, Any]:
        active = self.active_provider()
        return {
            "active_provider": active,
            "groq_configured": self.groq.is_configured(),
            "sarvam_configured": self.sarvam.is_configured(),
            "sarvam_quota_ok": not self._sarvam_quota_exhausted,
            "bhashini_configured": self.bhashini.is_configured(),
            "cloud_stt_ready": active in ("sarvam", "bhashini", "groq"),
            "realtime_ws_ready": active == "sarvam",
            "server_stt_ready": active in ("groq", "bhashini"),
            "fallback_stack": "IndicTrans2 + Faster-Whisper + Edge-TTS",
        }

    def detect_language(self, text: str, fallback_language: str = "en") -> dict[str, Any]:
        return self.lid.detect(text, fallback_language=fallback_language)

    async def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "en",
        content_type: str = "audio/webm",
    ) -> dict[str, Any]:
        provider = self.active_provider()
        if provider == "groq":
            try:
                return await self.groq.speech_to_text(
                    audio_bytes, filename=filename, language=language, content_type=content_type
                )
            except Exception as exc:
                logger.warning("Groq STT error (%s); falling back to Faster-Whisper", exc)
        elif provider == "sarvam":
            try:
                return await self.sarvam.speech_to_text(
                    audio_bytes, filename=filename, language=language, content_type=content_type
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 402, 403, 429):
                    self._sarvam_quota_exhausted = True
                logger.warning("Sarvam STT failed (%s); falling back to Faster-Whisper", exc)
            except Exception as exc:
                logger.warning("Sarvam STT error (%s); falling back to Faster-Whisper", exc)
        elif provider == "bhashini":
            try:
                return await self.bhashini.speech_to_text(audio_bytes, language=language)
            except Exception as exc:
                logger.warning("Bhashini STT error (%s); falling back to Faster-Whisper", exc)

        # Free local Faster-Whisper fallback (run off the asyncio event loop)
        try:
            import asyncio

            return await asyncio.to_thread(
                self.local_stack.speech_to_text, audio_bytes, filename, language
            )
        except Exception as exc:
            logger.warning("Faster-Whisper fallback failed: %s", exc)
            return {"transcript": "", "fallback": True, "reason": str(exc)}

    async def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or source_lang == target_lang:
            return text
        cache_key = (source_lang, target_lang, text)
        if cache_key in self._translation_cache:
            return self._translation_cache[cache_key]

        provider = self.active_provider()
        if provider == "sarvam":
            try:
                out = await self.sarvam.translate(text, source_lang, target_lang)
                if out:
                    self._translation_cache[cache_key] = out
                    return out
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 402, 403, 429):
                    self._sarvam_quota_exhausted = True
            except Exception:
                pass
        elif provider == "bhashini":
            try:
                out = await self.bhashini.translate(text, source_lang, target_lang)
                if out:
                    self._translation_cache[cache_key] = out
                    return out
            except Exception:
                pass

        out = await self.local_stack.translate(text, source_lang, target_lang)
        self._translation_cache[cache_key] = out
        return out

    async def normalize_for_nlp(self, text: str, detected: dict[str, Any]) -> str:
        """Convert Kannada/Hindi/Romanized Kannada input into English-friendly text for MuRIL/retrieval."""
        lang = detected.get("language", "en")
        if detected.get("is_romanized"):
            words = text.split()
            mapped = [ROMAN_KN_GLOSSARY.get(w.lower().strip("?,."), w) for w in words]
            return " ".join(mapped)
        if lang in ("kn", "hi"):
            translated = await self.translate(text, lang, "en")
            return translated or text
        return text

    async def text_to_speech(self, text: str, language: str = "en") -> dict[str, Any]:
        # Clean serial numbers like "1. " and URLs so the full question/answer is spoken naturally
        clean = re.sub(r"https?://\S+", "", text or "")
        clean = re.sub(r"(?:^|\n)\s*\d+\.\s+", " ", clean).strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean:
            return {"audio_base64": "", "mime_type": "audio/mpeg", "provider": "none"}

        cache_key = (language, clean)
        if cache_key in self._tts_mem_cache:
            return self._tts_mem_cache[cache_key]

        digest = hashlib.sha256(f"{language}:{clean}".encode("utf-8")).hexdigest()[:24]
        disk_file = self._tts_cache_dir / f"{digest}.mp3"
        if disk_file.exists():
            import base64

            b64 = base64.b64encode(disk_file.read_bytes()).decode("ascii")
            cached = {"audio_base64": b64, "mime_type": "audio/mpeg", "provider": "edge_tts_cached"}
            self._tts_mem_cache[cache_key] = cached
            return cached

        provider = self.active_provider()
        if provider == "sarvam":
            try:
                res = await self.sarvam.text_to_speech(clean, language=language)
                if res.get("audio_base64"):
                    self._tts_mem_cache[cache_key] = res
                    return res
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 402, 403, 429):
                    self._sarvam_quota_exhausted = True
            except Exception as exc:
                logger.warning("Sarvam TTS error, using Edge-TTS fallback: %s", exc)
        elif provider == "bhashini":
            try:
                res = await self.bhashini.text_to_speech(clean, language=language)
                if res.get("audio_base64"):
                    self._tts_mem_cache[cache_key] = res
                    return res
            except Exception as exc:
                logger.warning("Bhashini TTS error, using Edge-TTS fallback: %s", exc)

        # Free neural Edge-TTS fallback (English, Kannada, Hindi) + cache to memory & disk
        try:
            res = await self.local_stack.text_to_speech(clean, language=language)
            if res.get("audio_base64"):
                import base64

                self._tts_mem_cache[cache_key] = res
                self._tts_cache_dir.mkdir(parents=True, exist_ok=True)
                disk_file.write_bytes(base64.b64decode(res["audio_base64"]))
            return res
        except Exception as exc:
            logger.warning("Edge-TTS failed: %s", exc)
            return {"audio_base64": "", "mime_type": "audio/mpeg", "provider": "browser_fallback"}
