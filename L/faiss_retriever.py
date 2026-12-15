"""Multilingual-E5 + Sentence-Transformers + FAISS scheme retriever."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from L.db import list_schemes

logger = logging.getLogger(__name__)

INDEX_DIR = Path(__file__).resolve().parent / "index"
FAISS_INDEX_PATH = INDEX_DIR / "schemes.faiss"
SLUGS_PATH = INDEX_DIR / "slugs.json"
FINETUNED_MODEL_DIR = INDEX_DIR / "e5_finetuned"
BASE_E5_MODEL = "intfloat/multilingual-e5-small"

# Keyword aliases across English, Kannada, Hindi, and Romanized Kannada for precision boost
SCHEME_KEYWORDS: dict[str, list[str]] = {
    "airavata": ["airavata", "taxi", "ola", "uber", "cab", "driver", "auto rickshaw", "ಐರಾವತ", "ಟ್ಯಾಕ್ಸಿ", "एरावत", "टैक्सी"],
    "bys": ["bhagyalaxmi", "bhagya lakshmi", "girl child", "daughter", "school", "health insurance", "bpl", "ಭಾಗ್ಯಲಕ್ಷ್ಮಿ", "ಹೆಣ್ಣು ಮಗು", "ಮಗಳು", "ಶಾಲೆ", "भाग्यलक्ष्मी", "बेटी", "पढ़ाई"],
    "dlbe": ["direct loan", "business enterprise", "minority loan", "kmdc", "ವ್ಯಾಪಾರ ಸಾಲ", "व्यापार ऋण"],
    "gks": ["ganga kalyana", "borewell", "bore well", "irrigation", "farmer", "ಗಂಗಾ ಕಲ್ಯಾಣ", "ಬೋರ್‌ವೆಲ್", "ರೈತ", "गंगा कल्याण", "किसान", "सिंचाई"],
    "idcm": ["devadasi", "marriage", "ದೇವದಾಸಿ", "ಮದುವೆ", "देवदासी", "विवाह"],
    "iscwr": ["widow", "remarriage", "ವಿಧವಾ", "ಪುನರ್ವಿವಾಹ", "विधवा", "पुनर्विवाह"],
    "iftsm": ["simple marriage", "ಸರಳ ವಿವಾಹ", "सरल विवाह"],
    "karpy": ["krushy aranya", "aranya", "tree", "trees", "tree planting", "seedling", "pahani", "ಕೃಷಿ ಅರಣ್ಯ", "ಸಸಿ", "ಮರ", "वृक्षारोपण", "पौधे"],
    "kapy": ["kapy", "krushy aranya", "tree", "trees", "tree planting", "seedling", "pahani", "ಕೃಷಿ ಅರಣ್ಯ"],
    "madilu": ["madilu", "rural", "skill", "livelihood", "ಮಡಿಲು", "ಗ್ರಾಮೀಣ", "मडिलु"],
    "nsy": ["nekar", "weaver", "handloom", "powerloom", "ನೇಕಾರ", "ನೇಯ್ಗೆ", "नेकर", "बुनकर"],
    "pdos": ["prabhuddha", "prabuddha", "overseas", "abroad", "foreign", "scholarship", "ವಿದೇಶ", "ವಿದ್ಯಾರ್ಥಿವೇತನ", "विदेश", "छात्रवृत्ति"],
    "prerana": ["prerana", "shg", "self help group", "micro credit", "ಪ್ರೇರಣಾ", "ಸ್ವಸಹಾಯ", "प्रेरणा"],
    "samruddhischeme": ["samruddhi", "franchise", "retail", "sslc", "ಸಮೃದ್ಧಿ", "ಉದ್ಯಮ", "समृद्धि"],
    "ses": ["self employment", "kmdc", "handicraft", "minority", "ಸ್ವಯಂ ಉದ್ಯೋಗ", "स्वरोजगार"],
    "sss": ["shrama shakthi", "shrama shakti", "artisan", "ಶ್ರಮ ಶಕ್ತಿ", "श्रम शक्ति", "कारीगर"],
    "slg": ["law graduate", "stipend", "advocate", "llb", "lawyer", "ಕಾನೂನು ಪದವೀಧರ", "कानून", "वकील"],
    "subsidy-scheme-for-taxi": ["autorickshaw", "auto rickshaw", "goods vehicle", "taxi", "cab", "auto", "ಆಟೋ", "ऑटो रिक्शा"],
    "thayi-bhagya": ["thayi bhagya", "pregnant", "delivery", "hospital", "maternal", "ಮಗು", "ತಾಯಿ ಭಾಗ್ಯ", "ಗರ್ಭಿಣಿ", "ಹೆರಿಗೆ", "ताई भाग्य", "गर्भवती", "प्रसव"],
    "us": ["udyogini", "women", "woman", "women entrepreneur", "small business", "shop", "kswdc", "ಉದ್ಯೋಗಿನಿ", "ಮಹಿಳಾ ಉದ್ಯಮಿ", "उद्योगिनी", "महिला उद्यमी"],
    "unnati": ["unnati", "startup", "innovation", "ಉನ್ನತಿ", "ಸ್ಟಾರ್ಟಪ್", "उन्नति", "स्टार्टअप"],
    "vfas": ["vidyasiri", "hostel", "outside hostel", "food and accommodation", "post-matric", "college", "backward class", "obc", "scholarship", "ವಿದ್ಯಾಸಿರಿ", "ವಿದ್ಯಾರ್ಥಿ", "विद्यासिरी", "छात्रावास"],
}


def _scheme_document_text(scheme: dict[str, Any]) -> str:
    kws = " ".join(SCHEME_KEYWORDS.get(scheme["slug"], []))
    return (
        f"passage: {scheme['scheme_name']} ({scheme['category']}). "
        f"Keywords: {kws} {scheme.get('tags', '')}. "
        f"Details: {scheme.get('details', '')[:600]} "
        f"Eligibility: {scheme.get('eligibility_text', '')[:500]} "
        f"Benefits: {scheme.get('benefits', '')[:400]}"
    )


class FaissSchemeRetriever:
    """Retrieves top-K verified Karnataka schemes using multilingual-e5 + FAISS."""

    def __init__(self, model_name_or_path: str | None = None) -> None:
        self._model: Any = None
        self._index: Any = None
        self._slugs: list[str] = []
        self._schemes_by_slug: dict[str, dict[str, Any]] = {}
        self._custom_model_path = model_name_or_path

    def _load_schemes(self) -> list[dict[str, Any]]:
        schemes = list_schemes()
        self._schemes_by_slug = {s["slug"]: s for s in schemes}
        return schemes

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        model_ref = self._custom_model_path
        if not model_ref:
            model_ref = (
                str(FINETUNED_MODEL_DIR)
                if FINETUNED_MODEL_DIR.exists()
                else BASE_E5_MODEL
            )
        self._model = SentenceTransformer(model_ref, device="cpu")
        return self._model

    def build_index(self, force: bool = False) -> None:
        """Encode all verified schemes and persist a FAISS IndexFlatIP."""
        import faiss

        schemes = self._load_schemes()
        if not force and FAISS_INDEX_PATH.exists() and SLUGS_PATH.exists():
            saved_slugs = json.loads(SLUGS_PATH.read_text(encoding="utf-8"))
            if len(saved_slugs) == len(schemes):
                self._index = faiss.read_index(str(FAISS_INDEX_PATH))
                self._slugs = saved_slugs
                return

        model = self._get_model()
        docs = [_scheme_document_text(s) for s in schemes]
        embeddings = model.encode(docs, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.asarray(embeddings, dtype=np.float32)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(FAISS_INDEX_PATH))
        slugs = [s["slug"] for s in schemes]
        SLUGS_PATH.write_text(json.dumps(slugs), encoding="utf-8")

        self._index = index
        self._slugs = slugs

    def finetune_retriever(self, epochs: int = 1, max_pairs: int = 350) -> Path:
        """Fine-tune multilingual-e5 with MultipleNegativesRankingLoss on labeled scheme queries."""
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader

        dataset_file = Path(__file__).resolve().parent / "data" / "labeled_queries.json"
        if not dataset_file.exists():
            from L.labeled_queries import generate_dataset
            generate_dataset(dataset_file)

        records = json.loads(dataset_file.read_text(encoding="utf-8"))
        schemes = self._load_schemes()
        docs_by_slug = {s["slug"]: _scheme_document_text(s) for s in schemes}

        train_rows = [r for r in records if r.get("split") == "train"][:max_pairs]
        examples = [
            InputExample(
                texts=[f"query: {r['text']}", docs_by_slug[r["scheme_slug"]]]
            )
            for r in train_rows
            if r["scheme_slug"] in docs_by_slug
        ]

        model = SentenceTransformer(BASE_E5_MODEL, device="cpu")
        loader = DataLoader(examples, shuffle=True, batch_size=4)
        loss = losses.MultipleNegativesRankingLoss(model)
        model.fit(
            train_objectives=[(loader, loss)],
            epochs=epochs,
            warmup_steps=max(5, len(loader) // 10),
            show_progress_bar=True,
        )
        FINETUNED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save(str(FINETUNED_MODEL_DIR))
        self._model = model
        self.build_index(force=True)
        return FINETUNED_MODEL_DIR

    def _lexical_boost(self, query_lower: str, slug: str) -> float:
        scheme = self._schemes_by_slug.get(slug, {})
        score = 0.0
        name_lower = scheme.get("scheme_name", "").lower()
        if name_lower and name_lower in query_lower:
            score += 0.35
        if slug.lower() in re.findall(r"[a-z0-9-]+", query_lower):
            score += 0.25
        for kw in SCHEME_KEYWORDS.get(slug, []):
            kw_l = kw.lower()
            matched = (
                bool(re.search(rf"\b{re.escape(kw_l)}\b", query_lower))
                if kw_l.isascii()
                else (kw_l in query_lower)
            )
            if matched:
                score += 0.14
        return min(score, 0.45)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve Top-K schemes with semantic + keyword confidence score."""
        if not self._schemes_by_slug:
            self._load_schemes()

        q_clean = (query or "").strip()
        if not q_clean:
            return []
        q_lower = q_clean.lower()

        try:
            if self._index is None:
                self.build_index(force=False)
            model = self._get_model()
            q_emb = model.encode([f"query: {q_clean}"], normalize_embeddings=True, show_progress_bar=False)
            q_emb = np.asarray(q_emb, dtype=np.float32)
            scores, indices = self._index.search(q_emb, len(self._slugs))
            results: list[dict[str, Any]] = []
            for sim, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._slugs):
                    continue
                slug = self._slugs[idx]
                boost = self._lexical_boost(q_lower, slug)
                combined = float(sim) + boost
                scheme = dict(self._schemes_by_slug[slug])
                scheme["retrieval_score"] = round(combined, 4)
                scheme["semantic_score"] = round(float(sim), 4)
                results.append(scheme)
            results.sort(key=lambda x: x["retrieval_score"], reverse=True)
            return results[:top_k]
        except Exception as exc:
            logger.warning("FAISS retrieval fallback to lexical matching: %s", exc)
            scored: list[dict[str, Any]] = []
            q_tokens = set(re.findall(r"[\w]+", q_lower))
            for slug, s in self._schemes_by_slug.items():
                doc_tokens = set(re.findall(r"[\w]+", _scheme_document_text(s).lower()))
                overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
                boost = self._lexical_boost(q_lower, slug)
                total = overlap * 0.6 + boost
                item = dict(s)
                item["retrieval_score"] = round(total, 4)
                item["semantic_score"] = round(overlap, 4)
                scored.append(item)
            scored.sort(key=lambda x: x["retrieval_score"], reverse=True)
            return scored[:top_k]
