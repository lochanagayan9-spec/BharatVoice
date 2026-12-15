"""IndicLID language identification for English, Kannada, Hindi, and Romanized Kannada."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Romanized Kannada markers (common function words & scheme query terms)
ROMAN_KANNADA_MARKERS = {
    "nanna", "nanage", "nanu", "naanu", "nimma", "nimage", "neevu", "yava", "yaava",
    "yojana", "yojane", "sigutte", "sigutta", "siguthe", "arji", "hegide", "hege",
    "elli", "eshtu", "yeshtu", "vayassu", "aadaya", "aadaaya", "karnataka", "sahaya",
    "beku", "illa", "hudu", "hudugi", "mahile", "raitha", "vidyarthi", "kelsa",
    "kelasa", "odhu", "oduthiddene", "mane", "kudiyuva", "uddime", "salaga", "sala",
    "baddi", "daakhale", "dakhalegalu", "daakhalegalu", "pramana", "patra", "maahiti",
    "mahiti", "kodi", "heli", "gottilla", "dayavittu", "dhanyavada", "namaskara",
}

# Romanized Hindi markers (in case user types Hinglish)
ROMAN_HINDI_MARKERS = {
    "mera", "meri", "mere", "mujhe", "main", "hum", "aap", "kya", "kaise", "kaun",
    "kaunsa", "kaunsi", "milega", "milegi", "sarkari", "yojana", "paise", "umra",
    "umar", "aay", "kaam", "padhai", "padh", "raha", "rahi", "hun", "hoon", "hai",
    "hain", "nahi", "chahiye", "batao", "bataiye", "dastavez", "kagaz", "avedan",
    "namaste", "madad", "dhanyavad", "mahila", "kisan", "chhatra",
}


class IndicLIDService:
    """Uses AI4Bharat IndicLID (FTN/FTR) when available, with fast script + lexical verification."""

    def __init__(self) -> None:
        self._ftn_model: Any = None
        self._ftr_model: Any = None
        self._initialized = False

    def _try_load_models(self, download: bool = False) -> None:
        if self._initialized and not download:
            return
        self._initialized = True
        try:
            import fasttext  # type: ignore
            from huggingface_hub import hf_hub_download

            ftn_path = hf_hub_download(
                repo_id="ai4bharat/IndicLID-FTN",
                filename="model_baseline_roman.bin",
                local_files_only=not download,
            )
            self._ftn_model = fasttext.load_model(ftn_path)
            logger.info("Loaded IndicLID-FTN model")
        except Exception:
            if not download:
                return
            try:
                import fasttext  # type: ignore
                from huggingface_hub import hf_hub_download, list_repo_files

                for repo_id, attr in [
                    ("ai4bharat/IndicLID-FTN", "_ftn_model"),
                    ("ai4bharat/IndicLID-FTR", "_ftr_model"),
                ]:
                    files = list_repo_files(repo_id)
                    bin_files = [f for f in files if f.endswith(".bin")]
                    if bin_files:
                        p = hf_hub_download(repo_id=repo_id, filename=bin_files[0])
                        setattr(self, attr, fasttext.load_model(p))
            except Exception:
                pass

    def detect(self, text: str, fallback_language: str = "en") -> dict[str, Any]:
        """Detect language among en, kn, hi, and Romanized Kannada (kn_latn)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {"language": fallback_language, "script": "empty", "is_romanized": False, "confidence": 0.5}

        # 1. Native Unicode script check (deterministic & 100% accurate for Kannada & Devanagari)
        kn_chars = len(re.findall(r"[\u0C80-\u0CFF]", cleaned))
        hi_chars = len(re.findall(r"[\u0900-\u097F]", cleaned))
        latin_chars = len(re.findall(r"[A-Za-z]", cleaned))

        if kn_chars >= 2 and kn_chars >= hi_chars:
            return {"language": "kn", "script": "Kannada", "is_romanized": False, "confidence": 0.99}
        if hi_chars >= 2 and hi_chars > kn_chars:
            return {"language": "hi", "script": "Devanagari", "is_romanized": False, "confidence": 0.99}

        # 2. Romanized Indic text detection (Kannada vs Hindi vs English)
        tokens = set(re.findall(r"[a-z]+", cleaned.lower()))
        kn_hits = len(tokens & ROMAN_KANNADA_MARKERS)
        hi_hits = len(tokens & ROMAN_HINDI_MARKERS)

        if kn_hits >= 1 and kn_hits >= hi_hits:
            return {
                "language": "kn",
                "script": "Romanized-Kannada",
                "is_romanized": True,
                "confidence": min(0.95, 0.70 + 0.08 * kn_hits),
            }
        if hi_hits >= 2 and hi_hits > kn_hits:
            return {
                "language": "hi",
                "script": "Romanized-Hindi",
                "is_romanized": True,
                "confidence": min(0.95, 0.70 + 0.08 * hi_hits),
            }

        # 3. Try IndicLID-FTR if downloaded
        self._try_load_models()
        if self._ftr_model is not None and latin_chars >= 3:
            try:
                labels, probs = self._ftr_model.predict(cleaned.replace("\n", " "), k=1)
                lbl = labels[0].replace("__label__", "").lower()
                prob = float(probs[0])
                if "kan" in lbl and prob > 0.65:
                    return {"language": "kn", "script": "Romanized-Kannada", "is_romanized": True, "confidence": prob}
                if "hin" in lbl and prob > 0.75:
                    return {"language": "hi", "script": "Romanized-Hindi", "is_romanized": True, "confidence": prob}
            except Exception:
                pass

        # Numeric-only / short answers keep the active session language
        if latin_chars == 0:
            return {"language": fallback_language, "script": "Numeric", "is_romanized": False, "confidence": 0.8}

        return {"language": "en", "script": "Latin", "is_romanized": False, "confidence": 0.92}
