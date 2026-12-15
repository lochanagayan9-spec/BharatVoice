"""MuRIL NER token classifier + multilingual profile entity extractor for auto-filling."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BASE_MURIL_MODEL = "google/muril-base-cased"
NER_MODEL_DIR = Path(__file__).resolve().parent / "models" / "muril_ner"
NER_LABELS = ["O", "B-AGE", "I-AGE", "B-INCOME", "I-INCOME", "B-OCCUPATION", "I-OCCUPATION"]

KANNADA_DISTRICTS = [
    "Bengaluru", "Bangalore", "Mysuru", "Mysore", "Mangaluru", "Mangalore", "Hubballi", "Dharwad",
    "Belagavi", "Belgaum", "Kalaburagi", "Gulbarga", "Ballari", "Bellary", "Vijayapura", "Bijapur",
    "Shivamogga", "Shimoga", "Tumakuru", "Tumkur", "Davanagere", "Udupi", "Hassan", "Mandya",
    "Raichur", "Bidar", "Kolar", "Chikkaballapur", "Chitradurga", "Bagalkot", "Gadag", "Haveri",
    "Koppal", "Kodagu", "Chamarajanagar", "Chikkamagaluru", "Ramanagara", "Uttara Kannada", "Yadgir",
]

OCCUPATION_SYNONYMS: dict[str, list[str]] = {
    "Farmer": ["farmer", "agriculture", "cultivator", "ರೈತ", "ಕೃಷಿ", "raitha", "किसान", "खेती"],
    "Driver": ["driver", "taxi", "cab", "auto", "autorickshaw", "ಚಾಲಕ", "ಡ್ರೈವರ್", "ड्राइवर", "चालक"],
    "Weaver": ["weaver", "handloom", "powerloom", "textile", "ನೇಕಾರ", "ನೇಯ್ಗೆ", "बुनकर"],
    "Student": ["student", "college student", "post-matric", "studying", "phd", "ವಿದ್ಯಾರ್ಥಿ", "ಓದುತ್ತಿದ್ದೇನೆ", "vidyarthi", "छात्र", "छात्रा"],
    "Not Working": ["unemployed", "not working", "jobless", "no job", "ನಿರುದ್ಯೋಗಿ", "ಕೆಲಸ ಇಲ್ಲ", "ಬೆಲೆ ಇಲ್ಲ", "बेरोजगार", "काम नहीं"],
    "Homemaker": ["homemaker", "housewife", "ಗೃಹಿಣಿ", "गृहिणी"],
    "Artisan": ["artisan", "craftsman", "handicraft", "tailor", "carpenter", "ಕುಶಲಕರ್ಮಿ", "कारीगर"],
    "Self-Employed": ["self-employed", "self employed", "business", "shop", "entrepreneur", "startup", "ಸ್ವಯಂ ಉದ್ಯೋಗ", "ವ್ಯಾಪಾರ", "uddime", "व्यापार", "स्वरोजगार"],
    "Daily Wage Worker": ["daily wage", "labour", "worker", "coolie", "ಕಾರ್ಮಿಕ", "मजदूर"],
}

STUDY_SYNONYMS: dict[str, list[str]] = {
    "No Formal Schooling": ["no schooling", "illiterate", "uneducated", "ಶಾಲೆಗೆ ಹೋಗಿಲ್ಲ", "अनपढ़"],
    "Primary": ["primary", "5th", "7th", "8th", "ಪ್ರಾಥಮಿಕ", "प्राथमिक"],
    "10th / High School": ["10th", "sslc", "matric", "high school", "ಎಸ್ಎಸ್ಎಲ್ಸಿ", "10ನೇ", "दसवीं"],
    "12th / PUC": ["12th", "puc", "plus two", "intermediate", "ಪಿಯುಸಿ", "12ನೇ", "बारहवीं"],
    "Graduate": ["graduate", "degree", "bachelor", "btech", "be", "ba", "bsc", "bcom", "llb", "ಪದವಿ", "स्नातक"],
    "Postgraduate": ["postgraduate", "post graduate", "master", "msc", "mtech", "mba", "phd", "ಸ್ನಾತಕೋತ್ತರ", "परास्नातक"],
}


def train_muril_ner(
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    epochs: int = 2,
    max_train_samples: int = 420,
) -> Path:
    """Fine-tune google/muril-base-cased for token-level NER on labeled scheme queries."""
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    ds_path = dataset_path or (Path(__file__).resolve().parent.parent / "L" / "data" / "labeled_queries.json")
    if not ds_path.exists():
        from L.labeled_queries import generate_dataset
        generate_dataset(ds_path)

    rows = json.loads(ds_path.read_text(encoding="utf-8"))
    train_rows = [r for r in rows if r.get("split") == "train"][:max_train_samples]
    label2id = {lbl: i for i, lbl in enumerate(NER_LABELS)}
    id2label = {i: lbl for i, lbl in enumerate(NER_LABELS)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MURIL_MODEL)

    def encode_row(row: dict[str, Any]) -> dict[str, torch.Tensor]:
        text = row["text"]
        enc = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=64,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        labels = []
        spans = row.get("entities", [])
        for start, end in offsets:
            if start == 0 and end == 0:
                labels.append(-100)
                continue
            tag = "O"
            for sp in spans:
                if start >= sp["start"] and end <= sp["end"]:
                    prefix = "B-" if start == sp["start"] else "I-"
                    tag = f"{prefix}{sp['label']}"
                    break
            labels.append(label2id.get(tag, 0))
        out = {k: torch.tensor(v) for k, v in enc.items()}
        out["labels"] = torch.tensor(labels)
        return out

    class NerDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.samples = [encode_row(r) for r in items]

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return self.samples[idx]

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MURIL_MODEL,
        num_labels=len(NER_LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    out_dir = output_dir or NER_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        learning_rate=3e-5,
        save_strategy="no",
        logging_steps=20,
        report_to="none",
        use_cpu=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=NerDataset(train_rows))
    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return out_dir


NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

SCALE_WORDS = {
    "hundred": 100,
    "thousand": 1000,
    "k": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "lac": 100000,
    "lacs": 100000,
    "crore": 10000000,
    "crores": 10000000,
}


def _words_to_number(text: str) -> int | None:
    """Parse spoken English number phrases like 'twenty five' or 'one lakh twenty thousand'."""
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    total = 0.0
    current = 0.0
    found = False
    for tok in tokens:
        if re.match(r"^\d+(?:\.\d+)?$", tok):
            current += float(tok)
            found = True
        elif tok in NUMBER_WORDS:
            current += NUMBER_WORDS[tok]
            found = True
        elif tok == "hundred":
            current = (current or 1.0) * 100
            found = True
        elif tok in SCALE_WORDS:
            scale = SCALE_WORDS[tok]
            total += (current or 1.0) * scale
            current = 0.0
            found = True
        elif tok == "and":
            continue
    return int(total + current) if found else None


def _parse_indian_number(raw: str) -> int | None:
    cleaned = raw.replace(",", "").strip().lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(lakh|lakhs|lac|lacs|l|crore|crores|cr|k|thousand)?", cleaned)
    if m:
        val = float(m.group(1))
        unit = m.group(2) or ""
        if unit in ("lakh", "lakhs", "lac", "lacs", "l"):
            val *= 100000
        elif unit in ("crore", "crores", "cr"):
            val *= 10000000
        elif unit in ("k", "thousand"):
            val *= 1000
        return int(val)
    return _words_to_number(cleaned)


class MurilEntityExtractor:
    """Extracts citizen profile entities using fine-tuned MuRIL NER + multilingual parsers."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self._dir = model_dir or NER_MODEL_DIR
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._dir.exists() and (self._dir / "config.json").exists():
            try:
                from transformers import AutoModelForTokenClassification, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(str(self._dir))
                self._model = AutoModelForTokenClassification.from_pretrained(str(self._dir))
                self._model.eval()
            except Exception as exc:
                logger.warning("Could not load MuRIL NER checkpoint: %s", exc)

    def extract(self, text: str) -> dict[str, Any]:
        """Extract name, age, income, sex, nationality, state, address, occupation, study_level, category."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {}
        entities: dict[str, Any] = {}
        lower = cleaned.lower()

        # 0. Try fine-tuned MuRIL NER spans if present
        self._ensure_loaded()
        if self._model is not None and self._tokenizer is not None:
            try:
                import torch

                enc = self._tokenizer(
                    cleaned, return_tensors="pt", truncation=True, max_length=64, return_offsets_mapping=True
                )
                offsets = enc.pop("offset_mapping")[0].tolist()
                with torch.no_grad():
                    preds = torch.argmax(self._model(**enc).logits, dim=-1)[0].tolist()
                grouped: dict[str, list[tuple[int, int]]] = {}
                for (st, en), pid in zip(offsets, preds):
                    if st == 0 and en == 0:
                        continue
                    lbl = self._model.config.id2label.get(pid, "O")
                    if lbl != "O":
                        ent_type = lbl.split("-", 1)[1]
                        grouped.setdefault(ent_type, []).append((st, en))
                for ent_type, spans in grouped.items():
                    s_idx, e_idx = spans[0][0], spans[-1][1]
                    frag = cleaned[s_idx:e_idx].strip()
                    if ent_type == "AGE":
                        num = _parse_indian_number(frag)
                        if num and 1 <= num <= 110:
                            entities["age"] = num
                    elif ent_type == "INCOME":
                        num = _parse_indian_number(frag)
                        if num is not None and num >= 1000:
                            entities["income"] = num
            except Exception:
                pass

        # 1. Name extraction
        name_patterns = [
            r"(?:my name is|i am|this is|name\s*[:=-])\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
            r"(?:ನನ್ನ ಹೆಸರು|ಹೆಸರು)\s+([^\d,.\n]{2,30})",
            r"(?:मेरा नाम|नाम)\s+([^\d,.\n]{2,30})",
        ]
        for pat in name_patterns:
            m = re.search(pat, cleaned, re.IGNORECASE)
            if m:
                cand = m.group(1).strip(" .,:;-")
                if cand.lower() not in {"a", "an", "the", "student", "farmer", "driver", "indian"}:
                    entities["name"] = cand
                    break

        # 2. Age extraction
        age_patterns = [
            r"(?:age(?:\s+is)?|aged|i[' ]?m|vayassu|umar|umra|ವಯಸ್ಸು|उम्र)\s*[:=-]?\s*(\d{1,3})",
            r"(\d{1,3})\s*(?:years?\s*old|yrs?|varsha|ವರ್ಷ|साल)",
        ]
        for pat in age_patterns:
            m = re.search(pat, lower)
            if m:
                val = int(m.group(1))
                if 0 < val <= 110:
                    entities["age"] = val
                    break

        # 3. Annual Income extraction
        inc_patterns = [
            r"(?:income|earn(?:ing|s)?|salary|aadaya|aadaaya|aay|ಆದಾಯ|आय)\s*(?:is|of|:|=|-)?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?\s*(?:lakh|lakhs|lac|k|thousand)?)",
            r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?\s*(?:lakh|lakhs|lac|k|thousand)?)",
            r"(\d+(?:\.\d+)?\s*(?:lakh|lakhs|lac))",
        ]
        for pat in inc_patterns:
            m = re.search(pat, lower)
            if m:
                val = _parse_indian_number(m.group(1))
                if val is not None and val >= 1000:
                    entities["income"] = val
                    break

        # 4. Sex extraction
        def _has_kw(kws: list[str]) -> bool:
            return any(
                (bool(re.search(rf"\b{re.escape(kw)}\b", lower)) if kw.isascii() else (kw in lower))
                for kw in kws
            )

        if _has_kw(["female", "woman", "women", "girl", "widow", "ಮಹಿಳೆ", "ಹೆಣ್ಣು", "महिला", "औरत", "लड़की", "mahile"]):
            entities["sex"] = "Female"
        elif _has_kw(["male", "man", "boy", "ಪುರುಷ", "ಗಂಡು", "पुरुष", "लड़का"]):
            entities["sex"] = "Male"

        # 5. Nationality
        if _has_kw(["indian", "india", "ಭಾರತೀಯ", "भारतीय"]):
            entities["nationality"] = "Indian"

        # 6. State & District / Address
        if _has_kw(["karnataka", "ಕರ್ನಾಟಕ", "कर्नाटक"]):
            entities["state"] = "Karnataka"
        for dist in KANNADA_DISTRICTS:
            if _has_kw([dist.lower()]):
                entities["address"] = dist
                entities.setdefault("state", "Karnataka")
                break

        # 7. Occupation (avoid tagging parent as Student when asking about daughter/child's school)
        is_child_query = _has_kw(["daughter", "girl child", "child", "son", "ಮಗು", "ಮಗಳು", "बेटी", "बच्चे"])
        for occ, kws in OCCUPATION_SYNONYMS.items():
            if occ == "Student" and is_child_query and not _has_kw(["student", "ವಿದ್ಯಾರ್ಥಿ", "छात्र", "छात्रा"]):
                continue
            if _has_kw(kws):
                entities["occupation"] = occ
                break

        # 8. Level of Study (for non-working / students)
        for lvl, kws in STUDY_SYNONYMS.items():
            if _has_kw(kws):
                entities["study_level"] = lvl
                break

        # 9. Optional community/category hint from query
        if re.search(r"\bsc\b|scheduled caste|ಪರಿಶಿಷ್ಟ ಜಾತಿ|अनुसूचित जाति", lower):
            entities["category"] = "SC"
        elif re.search(r"\bst\b|scheduled tribe|ಪರಿಶಿಷ್ಟ ಪಂಗಡ|अनुसूचित जनजाति", lower):
            entities["category"] = "ST"
        elif any(w in lower for w in ["minority", "muslim", "christian", "jain", "sikh", "buddhist", "ಅಲ್ಪಸಂಖ್ಯಾತ", "अल्पसंख्यक"]):
            entities["category"] = "Minority"
        elif any(w in lower for w in ["obc", "backward class", "ಹಿಂದುಳಿದ", "पिछड़ा"]):
            entities["category"] = "OBC"
        elif "bpl" in lower or "below poverty" in lower:
            entities["is_bpl"] = True

        return entities
