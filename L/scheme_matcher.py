"""Trained Scheme Matching Model combining fine-tuned multilingual-e5 FAISS embeddings, section-level dense matching, fuzzy title resolution, and calibrated match isolation."""

from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from L.db import list_schemes
from L.faiss_retriever import (
    BASE_E5_MODEL,
    FINETUNED_MODEL_DIR,
    INDEX_DIR,
    SCHEME_KEYWORDS,
    FaissSchemeRetriever,
    _scheme_document_text,
)

logger = logging.getLogger(__name__)

MATCHER_MODEL_PATH = INDEX_DIR / "scheme_matcher.joblib"
SECTION_FAISS_PATH = INDEX_DIR / "scheme_sections.faiss"
SECTION_META_PATH = INDEX_DIR / "scheme_sections_meta.json"

# Canonical aliases (English, abbreviations, Kannada, Hindi, Romanized) for exact scheme detection
EXACT_ALIASES: dict[str, list[str]] = {
    "airavata": ["airavata", "airavatha", "ಐರಾವತ", "ऐरावत"],
    "bys": ["bhagyalaxmi", "bhagya laxmi", "bhagya lakshmi", "bhagyalakshmi", "ಭಾಗ್ಯಲಕ್ಷ್ಮಿ", "भाग्यलक्ष्मी"],
    "dlbe": ["direct loans for business enterprise", "direct loan for business", "business enterprise loan", "dlbe"],
    "gks": ["ganga kalyana", "gangakalyana", "ganga kalyan", "ಗಂಗಾ ಕಲ್ಯಾಣ", "गंगा कल्याण"],
    "idcm": ["devadasi children", "devadasi marriage", "devadasi", "ದೇವದಾಸಿ", "देवदासी"],
    "iscwr": ["sc widow remarriage", "widow remarriage", "ವಿಧವಾ ಪುನರ್ವಿವಾಹ", "विधवा पुनर्विवाह"],
    "iftsm": ["simple marriage", "ಸರಳ ವಿವಾಹ", "सरल विवाह"],
    "karpy": ["krushy aranya", "krushi aranya", "ಕೃಷಿ ಅರಣ್ಯ", "कृषि अरण्य"],
    "kapy": ["kapy"],
    "madilu": ["madilu", "ಮಡಿಲು", "मडिलु"],
    "nsy": ["nekar samman", "nekara samman", "nekar", "ನೇಕಾರ ಸಮ್ಮಾನ್", "ನೇಕಾರ", "नेकर सम्मान"],
    "pdos": ["prabhuddha", "prabuddha", "overseas scholarship", "ಪ್ರಬುದ್ಧ", "प्रबुद्ध"],
    "prerana": ["prerana", "micro credit finance", "ಪ್ರೇರಣಾ", "प्रेरणा"],
    "samruddhischeme": ["samruddhi", "ಸಮೃದ್ಧಿ", "समृद्धि"],
    "ses": ["self employment scheme", "kmdc self employment"],
    "sss": ["shrama shakthi", "shrama shakti", "ಶ್ರಮ ಶಕ್ತಿ", "श्रम शक्ति"],
    "slg": ["stipend to law graduates", "law graduates", "ಕಾನೂನು ಪದವೀಧರ"],
    "subsidy-scheme-for-taxi": ["subsidy scheme for purchase of taxi", "goods vehicle", "passenger autorickshaw"],
    "thayi-bhagya": ["thayi bhagya", "tayi bhagya", "thai bhagya", "ತಾಯಿ ಭಾಗ್ಯ", "ताई भाग्य"],
    "us": ["udyogini", "ಉದ್ಯೋಗಿನಿ", "उद्योगिनी"],
    "unnati": ["unnati", "ಉನ್ನತಿ", "उन्नति"],
    "vfas": ["vidyasiri", "vidya siri", "ವಿದ್ಯಾಸಿರಿ", "विद्यासिरी"],
}


def _word_match(term: str, text_lower: str) -> bool:
    t = term.lower()
    if t.isascii():
        return bool(re.search(rf"\b{re.escape(t)}\b", text_lower))
    return t in text_lower


GENERIC_SCHEME_WORDS = {
    "scheme", "yojana", "yojane", "karnataka", "subsidy", "incentive", "loan", "loans",
    "direct", "business", "enterprise", "self", "employment", "purchase", "taxi", "goods",
    "vehicle", "passenger", "autorickshaw", "simple", "marriage", "widow", "remarriage",
    "children", "micro", "credit", "finance", "law", "graduate", "graduates", "stipend",
    "overseas", "scholarship", "food", "accommodation", "comprehensive", "maternal",
    "healthcare", "kit",
}


def _fuzzy_name_similarity(query_lower: str, scheme_name_lower: str) -> float:
    q_words = [w for w in re.findall(r"[a-z]+", query_lower) if len(w) >= 4]
    s_words = [w for w in re.findall(r"[a-z]+", scheme_name_lower) if len(w) >= 4]
    if not q_words or not s_words:
        return 0.0
    best = 0.0
    for qw in q_words:
        for sw in s_words:
            if sw in GENERIC_SCHEME_WORDS:
                continue
            r = difflib.SequenceMatcher(None, qw, sw).ratio()
            if r > best:
                best = r
    return best


class SchemeMatcher:
    """Fine-tuned E5 + section-level FAISS + calibrated classifier that isolates only the asked scheme(s)."""

    def __init__(self) -> None:
        self.retriever = FaissSchemeRetriever()
        self._schemes: list[dict[str, Any]] = []
        self._by_slug: dict[str, dict[str, Any]] = {}
        self._sec_index: Any = None
        self._sec_meta: list[str] = []
        self._clf: LogisticRegression | None = None

    def _ensure_loaded(self) -> None:
        if not self._schemes:
            self._schemes = list_schemes()
            self._by_slug = {s["slug"]: s for s in self._schemes}
        self.retriever.build_index(force=False)
        if self._sec_index is None and SECTION_FAISS_PATH.exists() and SECTION_META_PATH.exists():
            import faiss

            self._sec_index = faiss.read_index(str(SECTION_FAISS_PATH))
            self._sec_meta = json.loads(SECTION_META_PATH.read_text(encoding="utf-8"))
        if self._clf is None and MATCHER_MODEL_PATH.exists():
            self._clf = joblib.load(MATCHER_MODEL_PATH)

    def build_section_index(self, force: bool = False) -> None:
        """Index granular sections (title, details, benefits, eligibility, docs, FAQs) in FAISS."""
        import faiss

        if not self._schemes:
            self._schemes = list_schemes()
            self._by_slug = {s["slug"]: s for s in self._schemes}

        if not force and SECTION_FAISS_PATH.exists() and SECTION_META_PATH.exists():
            self._sec_index = faiss.read_index(str(SECTION_FAISS_PATH))
            self._sec_meta = json.loads(SECTION_META_PATH.read_text(encoding="utf-8"))
            return

        model = self.retriever._get_model()
        passages: list[str] = []
        owners: list[str] = []
        for s in self._schemes:
            slug = s["slug"]
            kws = " ".join(SCHEME_KEYWORDS.get(slug, []))
            chunks = [
                f"passage: {s['scheme_name']} ({s['category']}). Keywords: {kws}",
                f"passage: {s['scheme_name']} benefits: {s.get('benefits', '')[:500]}",
                f"passage: {s['scheme_name']} eligibility: {s.get('eligibility_text', '')[:500]}",
                f"passage: {s['scheme_name']} documents & process: {s.get('documents_required', '')[:300]} {s.get('application_process', '')[:300]}",
            ]
            for ch in chunks:
                passages.append(ch)
                owners.append(slug)

        emb = np.asarray(model.encode(passages, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        idx = faiss.IndexFlatIP(emb.shape[1])
        idx.add(emb)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(idx, str(SECTION_FAISS_PATH))
        SECTION_META_PATH.write_text(json.dumps(owners), encoding="utf-8")
        self._sec_index = idx
        self._sec_meta = owners

    def _compute_features(self, query: str) -> list[dict[str, Any]]:
        """Compute dense + section + alias + fuzzy features for every scheme."""
        self._ensure_loaded()
        if self._sec_index is None:
            self.build_section_index(force=False)

        q_clean = (query or "").strip()
        q_lower = q_clean.lower()
        model = self.retriever._get_model()
        q_emb = np.asarray(
            model.encode([f"query: {q_clean}"], normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

        # Whole-scheme FAISS similarities
        sims, idxs = self.retriever._index.search(q_emb, len(self.retriever._slugs))
        doc_sim_map: dict[str, float] = {}
        for sim, i in zip(sims[0], idxs[0]):
            if 0 <= i < len(self.retriever._slugs):
                doc_sim_map[self.retriever._slugs[i]] = float(sim)

        # Section-level max FAISS similarities
        s_sims, s_idxs = self._sec_index.search(q_emb, len(self._sec_meta))
        sec_sim_map: dict[str, float] = {}
        for sim, i in zip(s_sims[0], s_idxs[0]):
            if 0 <= i < len(self._sec_meta):
                sl = self._sec_meta[i]
                sec_sim_map[sl] = max(sec_sim_map.get(sl, 0.0), float(sim))

        rows: list[dict[str, Any]] = []
        for s in self._schemes:
            slug = s["slug"]
            doc_sim = doc_sim_map.get(slug, 0.0)
            sec_sim = sec_sim_map.get(slug, doc_sim)

            alias_hit = 0.0
            for al in EXACT_ALIASES.get(slug, []):
                if _word_match(al, q_lower):
                    alias_hit = 1.0
                    break
            if s["scheme_name"].lower() in q_lower:
                alias_hit = 1.0

            kw_hits = sum(1 for kw in SCHEME_KEYWORDS.get(slug, []) if _word_match(kw, q_lower))
            kw_score = min(1.0, kw_hits / 2.0)
            fuzzy = _fuzzy_name_similarity(q_lower, s["scheme_name"].lower())

            rows.append(
                {
                    "slug": slug,
                    "scheme": s,
                    "doc_sim": doc_sim,
                    "sec_sim": sec_sim,
                    "alias_hit": alias_hit,
                    "kw_score": kw_score,
                    "fuzzy": fuzzy,
                    "features": [doc_sim, sec_sim, alias_hit, kw_score, fuzzy],
                }
            )
        return rows

    def train(self, max_e5_pairs: int = 128, epochs: int = 1) -> dict[str, Any]:
        """Fine-tune multilingual-e5, build section FAISS index, and fit calibrated SchemeMatcher."""
        dataset_path = Path(__file__).resolve().parent / "data" / "labeled_queries.json"
        if not dataset_path.exists():
            from L.labeled_queries import generate_dataset
            generate_dataset(dataset_path)

        # 1. Fine-tune multilingual-e5 retriever and rebuild FAISS index
        self.retriever.finetune_retriever(epochs=epochs, max_pairs=max_e5_pairs)
        self.build_section_index(force=True)

        # 2. Train calibrated pairwise SchemeMatcher on train split
        records = json.loads(dataset_path.read_text(encoding="utf-8"))
        train_rows = [r for r in records if r.get("split") == "train"][:240]
        X: list[list[float]] = []
        y: list[int] = []
        for r in train_rows:
            target = r["scheme_slug"]
            feats = self._compute_features(r["text"])
            feats.sort(key=lambda x: x["sec_sim"], reverse=True)
            pos = next((f for f in feats if f["slug"] == target), None)
            if pos:
                X.append(pos["features"])
                y.append(1)
            # Pick hardest negative
            negs = [f for f in feats if f["slug"] != target][:2]
            for neg in negs:
                X.append(neg["features"])
                y.append(0)

        clf = LogisticRegression(max_iter=500, class_weight="balanced")
        clf.fit(np.array(X), np.array(y))
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, MATCHER_MODEL_PATH)
        self._clf = clf
        return {"trained_examples": len(y), "model_path": str(MATCHER_MODEL_PATH)}

    def match(self, query: str, max_results: int = 3) -> dict[str, Any]:
        """
        Match ONLY the scheme(s) explicitly mentioned or asked for by the user.
        Returns exact single-scheme matches alone (nothing else), or empty if out-of-scope.
        """
        q_clean = (query or "").strip()
        if not q_clean:
            return {"schemes": [], "explicit_match": False, "top_score": 0.0}

        rows = self._compute_features(q_clean)
        for r in rows:
            if self._clf is not None:
                prob = float(self._clf.predict_proba([r["features"]])[0][1])
            else:
                prob = (
                    0.40 * r["doc_sim"]
                    + 0.35 * r["sec_sim"]
                    + 0.30 * r["alias_hit"]
                    + 0.15 * r["kw_score"]
                    + 0.10 * (r["fuzzy"] if r["fuzzy"] >= 0.84 else 0.0)
                )
            r["match_prob"] = round(prob, 4)

        rows.sort(
            key=lambda x: (x["alias_hit"], x["match_prob"], x["sec_sim"], x["doc_sim"]),
            reverse=True,
        )

        # 1. Explicit scheme name / alias / high-confidence fuzzy match -> return ONLY that scheme(s)
        explicit = [r for r in rows if r["alias_hit"] >= 1.0 or r["fuzzy"] >= 0.86]
        if explicit:
            # Handle twin records like krushy aranya (karpy/kapy) only if query literally hits both
            top_alias = [r for r in explicit if r["alias_hit"] >= 1.0] or [explicit[0]]
            # Keep only the primary canonical match unless multiple distinct schemes were literally named
            if len(top_alias) > 1 and not any(w in q_clean.lower() for w in [" and ", " vs ", " or "]):
                top_alias = [top_alias[0]]
            chosen = []
            for r in top_alias[:max_results]:
                sc = dict(r["scheme"])
                sc["retrieval_score"] = max(r["match_prob"], 0.95)
                sc["semantic_score"] = round(r["sec_sim"], 4)
                chosen.append(sc)
            return {
                "schemes": chosen,
                "explicit_match": True,
                "top_score": chosen[0]["retrieval_score"],
            }

        # 2. Topic/need query without explicit name: require genuine embedding & keyword relevance
        best = rows[0]
        # Accept strong keyword match even when phrasing is brief/colloquial, or strong dense E5 similarity
        if best["kw_score"] >= 0.5:
            if best["sec_sim"] < 0.58 and best["doc_sim"] < 0.58:
                return {"schemes": [], "explicit_match": False, "top_score": round(best["sec_sim"], 4)}
        elif best["kw_score"] > 0.0:
            if best["sec_sim"] < 0.66 and best["doc_sim"] < 0.66:
                return {"schemes": [], "explicit_match": False, "top_score": round(best["sec_sim"], 4)}
        elif best["sec_sim"] < 0.76 and best["doc_sim"] < 0.76:
            return {"schemes": [], "explicit_match": False, "top_score": round(best["sec_sim"], 4)}

        # If top-1 clearly dominates rank-2 (or has stronger keyword score), return ONLY top-1!
        selected = [best]
        if len(rows) > 1:
            second = rows[1]
            if (
                (best["kw_score"] <= second["kw_score"])
                and (best["match_prob"] - second["match_prob"] < 0.12)
                and (second["sec_sim"] >= 0.78 or second["kw_score"] > 0.4)
            ):
                selected.append(second)

        chosen = []
        for r in selected[:max_results]:
            sc = dict(r["scheme"])
            sc["retrieval_score"] = round(max(r["match_prob"], r["sec_sim"]), 4)
            sc["semantic_score"] = round(r["sec_sim"], 4)
            chosen.append(sc)

        return {
            "schemes": chosen,
            "explicit_match": False,
            "top_score": chosen[0]["retrieval_score"] if chosen else 0.0,
        }
