"""Free / No-API-Key fallback stack: IndicTrans2 (NMT), Faster-Whisper (STT), and Edge-TTS (TTS)."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import dotenv_values

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

EDGE_TTS_VOICES = {
    "en": ["en-IN-NeerjaNeural", "en-IN-PrabhatNeural"],
    "kn": ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"],
    "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
}

INDICTRANS_LANG_MAP = {
    "en": "eng_Latn",
    "kn": "kan_Knda",
    "hi": "hin_Deva",
}


def _get_hf_token() -> str | None:
    if ENV_PATH.exists():
        tok = (dotenv_values(ENV_PATH).get("HF_TOKEN") or "").strip()
        if tok:
            return tok
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    return tok or None


class LocalFallbackStack:
    """Implements IndicTrans2 + Faster-Whisper + Edge-TTS local/free fallbacks."""

    def __init__(self) -> None:
        self._whisper_small: Any = None
        self._whisper_base: Any = None
        self._it2_en_indic: tuple[Any, Any] | None = None
        self._it2_indic_en: tuple[Any, Any] | None = None
        self._it2_processor: Any = None
        self._it2_unavailable = False
        self._nmt_sem = asyncio.Semaphore(4)

    def _get_whisper(self, size: str = "base") -> Any:
        from faster_whisper import WhisperModel

        threads = os.cpu_count() or 4
        if size == "small":
            if self._whisper_small is None:
                self._whisper_small = WhisperModel(
                    "small", device="cpu", compute_type="int8", cpu_threads=threads
                )
            return self._whisper_small
        if self._whisper_base is None:
            self._whisper_base = WhisperModel(
                "base", device="cpu", compute_type="int8", cpu_threads=threads
            )
        return self._whisper_base

    def _decode_audio_16k(self, audio_bytes: bytes) -> np.ndarray:
        """Decode arbitrary browser/uploaded audio bytes (.wav/.webm/.mp3/.ogg) to 16kHz mono float32."""
        import wave

        # Fast-path for 16kHz PCM WAV recorded directly by the browser AudioContext
        if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    raw = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if ch > 1:
                        pcm = pcm.reshape(-1, ch).mean(axis=1)
                    if sr == 16000:
                        return pcm
            except Exception:
                pass

        import av

        container = av.open(io.BytesIO(audio_bytes))
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray()[0])
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray()[0])
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)

    def speech_to_text(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "en",
    ) -> dict[str, Any]:
        """Transcribe uploaded audio bytes locally using Faster-Whisper (en, kn, hi)."""
        audio_np = self._decode_audio_16k(audio_bytes)
        if audio_np.size == 0:
            return {"transcript": "", "language_code": language, "provider": "faster_whisper"}

        prompts = {
            "en": "Government welfare scheme assistant in India.",
            "hi": "नमस्ते, मेरा नाम, उम्र, आय, राज्य, जिला, कर्नाटक सरकारी योजना।",
        }
        # Unified base int8 + greedy decoding cuts CPU latency to ~1s across en, kn, and hi
        model = self._get_whisper("base")
        lang_arg = language if language in ("en", "kn", "hi") else None
        kwargs: dict[str, Any] = {
            "language": lang_arg,
            "beam_size": 1,
            "without_timestamps": True,
            "condition_on_previous_text": False,
        }
        if language in prompts:
            kwargs["initial_prompt"] = prompts[language]
        segments, info = model.transcribe(audio_np, **kwargs)
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        return {
            "transcript": transcript,
            "language_code": getattr(info, "language", language) or language,
            "provider": "faster_whisper",
        }

    def _load_indictrans2(self, direction: str) -> tuple[Any, Any, Any] | None:
        if self._it2_unavailable:
            return None
        token = _get_hf_token()
        local_only = token is None
        try:
            import torch
            from IndicTransToolkit.processor import IndicProcessor
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            if self._it2_processor is None:
                self._it2_processor = IndicProcessor(inference=True)

            if direction == "en-indic":
                if self._it2_en_indic is None:
                    mid = "ai4bharat/indictrans2-en-indic-dist-200M"
                    tok = AutoTokenizer.from_pretrained(
                        mid, trust_remote_code=True, token=token, local_files_only=local_only
                    )
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(
                        mid,
                        trust_remote_code=True,
                        torch_dtype=torch.float32,
                        token=token,
                        local_files_only=local_only,
                    )
                    mdl.eval()
                    self._it2_en_indic = (tok, mdl)
                return (*self._it2_en_indic, self._it2_processor)

            if self._it2_indic_en is None:
                mid = "ai4bharat/indictrans2-indic-en-dist-200M"
                tok = AutoTokenizer.from_pretrained(
                    mid, trust_remote_code=True, token=token, local_files_only=local_only
                )
                mdl = AutoModelForSeq2SeqLM.from_pretrained(
                    mid,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    token=token,
                    local_files_only=local_only,
                )
                mdl.eval()
                self._it2_indic_en = (tok, mdl)
            return (*self._it2_indic_en, self._it2_processor)
        except Exception as exc:
            logger.info("IndicTrans2 unavailable locally (%s); using free web NMT fallback", exc)
            self._it2_unavailable = True
            return None

    def _translate_indictrans2(self, text: str, source_lang: str, target_lang: str) -> str | None:
        src = INDICTRANS_LANG_MAP.get(source_lang)
        tgt = INDICTRANS_LANG_MAP.get(target_lang)
        if not src or not tgt:
            return None
        direction = "en-indic" if source_lang == "en" else "indic-en"
        loaded = self._load_indictrans2(direction)
        if loaded is None:
            return None
        import torch

        tok, mdl, ip = loaded
        batch = ip.preprocess_batch([text[:1200]], src_lang=src, tgt_lang=tgt)
        inputs = tok(batch, padding="longest", truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            tokens = mdl.generate(**inputs, num_beams=3, max_length=256)
        decoded = tok.batch_decode(tokens, skip_special_tokens=True)
        out = ip.postprocess_batch(decoded, tgt_lang=tgt)
        return out[0].strip() if out else None

    async def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using IndicTrans2 first, then free GTX/MyMemory if gated."""
        if not text or source_lang == target_lang:
            return text

        async with self._nmt_sem:
            # If Indic -> Indic, pivot via English for IndicTrans2
            if source_lang != "en" and target_lang != "en":
                en_text = self._translate_indictrans2(text, source_lang, "en")
                if en_text:
                    final = self._translate_indictrans2(en_text, "en", target_lang)
                    if final:
                        return final
            else:
                it2_out = self._translate_indictrans2(text, source_lang, target_lang)
                if it2_out:
                    return it2_out

            # Free web fallback when IndicTrans2 repo is gated / no HF_TOKEN
            try:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.get(
                        "https://translate.googleapis.com/translate_a/single",
                        params={
                            "client": "gtx",
                            "sl": source_lang,
                            "tl": target_lang,
                            "dt": "t",
                            "q": text[:3000],
                        },
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = [seg[0] for seg in (data[0] or []) if seg and seg[0]]
                        if parts:
                            return "".join(parts).strip()
            except Exception:
                pass

            if len(text) <= 450:
                try:
                    from deep_translator import MyMemoryTranslator

                    src_code = f"{source_lang}-IN" if source_lang in ("en", "kn", "hi") else source_lang
                    tgt_code = f"{target_lang}-IN" if target_lang in ("en", "kn", "hi") else target_lang
                    res = await asyncio.to_thread(
                        MyMemoryTranslator(source=src_code, target=tgt_code).translate, text
                    )
                    if res:
                        return res.strip()
                except Exception:
                    pass

            return text

    async def _stream_edge_tts(self, text: str, voice: str) -> bytes:
        import edge_tts

        comm = edge_tts.Communicate(text[:1800], voice)
        audio_bytes = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                audio_bytes.extend(chunk["data"])
        return bytes(audio_bytes)

    async def _google_tts(self, text: str, language: str = "en") -> bytes:
        tl = language if language in ("en", "kn", "hi") else "en"
        # Split into <=180-char segments at sentence/space boundaries for translate_tts
        words = text.split()
        chunks: list[str] = []
        cur: list[str] = []
        for w in words:
            if sum(len(x) + 1 for x in cur) + len(w) > 180 and cur:
                chunks.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            chunks.append(" ".join(cur))

        out = bytearray()
        async with httpx.AsyncClient(timeout=6.0) as client:
            for ch in chunks[:8]:
                r = await client.get(
                    "https://translate.google.com/translate_tts",
                    params={"ie": "UTF-8", "client": "tw-ob", "tl": tl, "q": ch},
                )
                if r.status_code == 200 and r.content:
                    out.extend(r.content)
        return bytes(out)

    async def text_to_speech(self, text: str, language: str = "en") -> dict[str, Any]:
        """Generate neural MP3 audio swiftly (Edge-TTS with 3.5s cap -> instant Google TTS fallback)."""
        voices = EDGE_TTS_VOICES.get(language, ["en-IN-NeerjaNeural"])
        try:
            audio_bytes = await asyncio.wait_for(
                self._stream_edge_tts(text, voices[0]), timeout=3.5
            )
            if audio_bytes:
                b64 = base64.b64encode(audio_bytes).decode("ascii")
                return {"audio_base64": b64, "mime_type": "audio/mpeg", "provider": "edge_tts"}
        except Exception as exc:
            logger.warning("Edge-TTS %s skipped (%s); using fast Google TTS", voices[0], exc)

        try:
            g_bytes = await self._google_tts(text, language=language)
            if g_bytes:
                b64 = base64.b64encode(g_bytes).decode("ascii")
                return {"audio_base64": b64, "mime_type": "audio/mpeg", "provider": "gtts_fast"}
        except Exception as exc:
            logger.warning("Fast Google TTS failed: %s", exc)

        return {"audio_base64": "", "mime_type": "audio/mpeg", "provider": "browser_fallback"}
