"""MuRIL (google/muril-base-cased) intent classifier (full fine-tuning + fast MuRIL embedding head)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

BASE_MURIL_MODEL = "google/muril-base-cased"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "muril_intent"
HEAD_PATH = Path(__file__).resolve().parent / "models" / "muril_intent_head.joblib"

INTENT_LABELS = [
    "eligibility",
    "documents",
    "how_to_apply",
    "benefits",
    "grievance",
    "scheme_search",
]

INTENT_KEYWORDS = {
    "documents": [
        "document", "documents", "certificate", "proof", "aadhaar", "ration", "passbook",
        "ದಾಖಲೆ", "ಪ್ರಮಾಣಪತ್ರ", "ಡಾಕ್ಯುಮೆಂಟ್", "दस्तावेज", "कागज", "प्रमाणपत्र", "daakhale", "daakhalegalu",
    ],
    "how_to_apply": [
        "how to apply", "apply", "register", "registration", "link", "portal", "step", "process", "form",
        "ಹೇಗೆ ಅರ್ಜಿ", "ಅರ್ಜಿ", "ಲಿಂಕ್", "आवेदन", "प्रक्रिया", "वेबसाइट", "arji", "hege", "sallisuvudu",
    ],
    "benefits": [
        "benefit", "benefits", "money", "amount", "subsidy", "loan", "scholarship", "stipend", "how much",
        "ಪ್ರಯೋಜನ", "ಹಣ", "ಸಬ್ಸಿಡಿ", "ಲಾಭ", "लाभ", "सहायता", "सब्सिडी", "राशि", "eshtu", "hana", "laabha",
    ],
    "grievance": [
        "complaint", "grievance", "delay", "delayed", "rejected", "problem", "helpline", "not received", "stuck",
        "ದೂರು", "ಸಹಾಯವಾಣಿ", "ತಡವಾಗಿದೆ", "शिकायत", "हेल्पलाइन", "अटका", "complaint", "gottilla",
    ],
    "eligibility": [
        "eligible", "eligibility", "qualify", "criteria", "age", "income", "can i get", "who can",
        "ಅರ್ಹ", "ಅರ್ಹತೆ", "ಸಿಗುತ್ತದೆಯೇ", "पात्र", "पात्रता", "योग्य", "sigutte", "sigutta", "barutta",
    ],
}


def _encode_with_muril(texts: list[str], tokenizer: Any, encoder: Any, batch_size: int = 32) -> np.ndarray:
    import torch

    vecs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            out = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vecs.append(normed.cpu().numpy())
    return np.vstack(vecs)


def train_muril_representation_head(
    dataset_path: Path | None = None,
    head_path: Path | None = None,
) -> Path:
    """Encode all labeled queries with google/muril-base-cased + char/word TF-IDF and train calibrated head."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel, AutoTokenizer

    ds_path = dataset_path or (Path(__file__).resolve().parent.parent / "L" / "data" / "labeled_queries.json")
    if not ds_path.exists():
        from L.labeled_queries import generate_dataset
        generate_dataset(ds_path)

    rows = json.loads(ds_path.read_text(encoding="utf-8"))
    train_rows = [r for r in rows if r.get("split") in ("train", "val")]
    texts = [r["text"] for r in train_rows]
    y = [r["intent"] for r in train_rows]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MURIL_MODEL)
    encoder = AutoModel.from_pretrained(BASE_MURIL_MODEL)
    encoder.eval()

    X_muril = _encode_with_muril(texts, tokenizer, encoder)
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=3500, sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(texts)
    X = hstack([X_muril, X_tfidf])

    clf = LogisticRegression(max_iter=1000, C=4.0, class_weight="balanced")
    clf.fit(X, y)

    out_path = head_path or HEAD_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": clf, "tfidf": tfidf, "base_model": BASE_MURIL_MODEL}, out_path)
    return out_path


def train_muril_intent(
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    epochs: int = 2,
    max_train_samples: int = 420,
) -> Path:
    """Full end-to-end fine-tuning of google/muril-base-cased (recommended on GPU)."""
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    ds_path = dataset_path or (Path(__file__).resolve().parent.parent / "L" / "data" / "labeled_queries.json")
    if not ds_path.exists():
        from L.labeled_queries import generate_dataset
        generate_dataset(ds_path)

    rows = json.loads(ds_path.read_text(encoding="utf-8"))
    label2id = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}
    id2label = {i: lbl for i, lbl in enumerate(INTENT_LABELS)}

    train_rows = [r for r in rows if r.get("split") == "train"][:max_train_samples]
    val_rows = [r for r in rows if r.get("split") == "val"][:120]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MURIL_MODEL)

    class IntentDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.enc = tokenizer(
                [x["text"] for x in items],
                truncation=True,
                padding="max_length",
                max_length=64,
            )
            self.labels = [label2id[x["intent"]] for x in items]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MURIL_MODEL,
        num_labels=len(INTENT_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    out_dir = output_dir or MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        weight_decay=0.01,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=IntentDataset(train_rows),
        eval_dataset=IntentDataset(val_rows),
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return out_dir


class MurilIntentClassifier:
    """Predicts user query intent using MuRIL (fine-tuned or MuRIL representation head)."""

    def __init__(self, model_dir: Path | None = None, head_path: Path | None = None) -> None:
        self._dir = model_dir or MODEL_DIR
        self._head_path = head_path or HEAD_PATH
        self._tokenizer: Any = None
        self._model: Any = None
        self._encoder: Any = None
        self._head_clf: Any = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._dir.exists() and (self._dir / "config.json").exists():
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(str(self._dir))
                self._model = AutoModelForSequenceClassification.from_pretrained(str(self._dir))
                self._model.eval()
                return
            except Exception as exc:
                logger.warning("Could not load fine-tuned MuRIL checkpoint: %s", exc)

        if self._head_path.exists():
            try:
                from transformers import AutoModel, AutoTokenizer

                bundle = joblib.load(self._head_path)
                base_name = bundle.get("base_model", BASE_MURIL_MODEL)
                self._tokenizer = AutoTokenizer.from_pretrained(base_name)
                self._encoder = AutoModel.from_pretrained(base_name)
                self._encoder.eval()
                self._head_clf = bundle["classifier"]
                self._head_tfidf = bundle.get("tfidf")
                logger.info("Loaded MuRIL representation intent head from %s", self._head_path)
            except Exception as exc:
                logger.warning("Could not load MuRIL representation head: %s", exc)

    def predict(self, text: str) -> dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            return {"intent": "scheme_search", "confidence": 0.5, "source": "default"}

        self._ensure_loaded()
        if self._model is not None and self._tokenizer is not None:
            try:
                import torch

                inputs = self._tokenizer(
                    cleaned, return_tensors="pt", truncation=True, max_length=64
                )
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)[0]
                    best_idx = int(torch.argmax(probs).item())
                    conf = float(probs[best_idx].item())
                    label = self._model.config.id2label.get(best_idx, INTENT_LABELS[best_idx])
                return {"intent": label, "confidence": round(conf, 4), "source": "muril_finetuned"}
            except Exception as exc:
                logger.warning("MuRIL intent inference error: %s", exc)

        if self._head_clf is not None and self._encoder is not None and self._tokenizer is not None:
            try:
                from scipy.sparse import hstack

                vec = _encode_with_muril([cleaned], self._tokenizer, self._encoder, batch_size=1)
                if getattr(self, "_head_tfidf", None) is not None:
                    vec = hstack([vec, self._head_tfidf.transform([cleaned])])
                probs = self._head_clf.predict_proba(vec)[0]
                best_idx = int(np.argmax(probs))
                label = str(self._head_clf.classes_[best_idx])
                return {"intent": label, "confidence": round(float(probs[best_idx]), 4), "source": "muril_head"}
            except Exception as exc:
                logger.warning("MuRIL head inference error: %s", exc)

        # Deterministic multilingual lexical fallback
        lower = cleaned.lower()
        for intent, kws in INTENT_KEYWORDS.items():
            for kw in kws:
                if kw in lower or re.search(rf"\b{re.escape(kw)}\b", lower):
                    return {"intent": intent, "confidence": 0.85, "source": "lexical"}

        return {"intent": "scheme_search", "confidence": 0.72, "source": "lexical"}
