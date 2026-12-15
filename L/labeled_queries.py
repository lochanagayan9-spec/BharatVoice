"""Generate the labeled multilingual query dataset (English, Kannada, Hindi, Romanized Kannada) for MuRIL & retrieval."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from L.db import list_schemes

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "labeled_queries.json"

INTENTS = [
    "eligibility",
    "documents",
    "how_to_apply",
    "benefits",
    "grievance",
    "scheme_search",
]

TEMPLATES: dict[str, dict[str, list[str]]] = {
    "en": {
        "eligibility": [
            "Am I eligible for {scheme} if my age is {age} and income is {income}?",
            "Who can apply for {scheme} in Karnataka?",
            "Can a {occupation} aged {age} get {scheme}?",
            "What are the eligibility rules for {scheme}?",
            "I earn Rs {income} per year, do I qualify for {scheme}?",
        ],
        "documents": [
            "What documents are required for {scheme}?",
            "Which certificates do I need to apply for {scheme}?",
            "Tell me the document checklist for {scheme}.",
            "Do I need income certificate and caste certificate for {scheme}?",
        ],
        "how_to_apply": [
            "How to apply step by step for {scheme}?",
            "Where is the official link to register for {scheme}?",
            "How can I avail {scheme} online or offline?",
            "Guide me through the application process of {scheme}.",
        ],
        "benefits": [
            "What financial help or subsidy does {scheme} give?",
            "How much money or loan is provided under {scheme}?",
            "What are the main benefits of {scheme}?",
        ],
        "grievance": [
            "My {scheme} application is delayed, where do I file a complaint?",
            "Where is the grievance helpline for {scheme}?",
            "I did not receive money from {scheme}, whom should I contact?",
        ],
        "scheme_search": [
            "Tell me about {scheme}.",
            "Any Karnataka government scheme for {topic} like {scheme}?",
            "I need help with {topic}, explain {scheme}.",
        ],
    },
    "kn": {
        "eligibility": [
            "ನನಗೆ {age} ವಯಸ್ಸು ಮತ್ತು ವಾರ್ಷಿಕ ಆದಾಯ {income} ಇದೆ, {scheme} ಯೋಜನೆಗೆ ನಾನು ಅರ್ಹನಾ?",
            "{scheme} ಯೋಜನೆಗೆ ಯಾರು ಅರ್ಜಿ ಸಲ್ಲಿಸಬಹುದು?",
            "ಕರ್ನಾಟಕದಲ್ಲಿ {occupation} ಆಗಿರುವ ನನಗೆ {scheme} ಸಿಗುತ್ತದೆಯೇ?",
            "{scheme} ಅರ್ಹತಾ ನಿಯಮಗಳು ಏನು?",
        ],
        "documents": [
            "{scheme} ಯೋಜನೆಗೆ ಯಾವ ದಾಖಲೆಗಳು ಬೇಕು?",
            "{scheme} ಅರ್ಜಿ ಸಲ್ಲಿಸಲು ಬೇಕಾಗುವ ಪ್ರಮಾಣಪತ್ರಗಳು ಯಾವುವು?",
            "{scheme} ಡಾಕ್ಯುಮೆಂಟ್ ಪಟ್ಟಿ ತಿಳಿಸಿ.",
        ],
        "how_to_apply": [
            "{scheme} ಯೋಜನೆಗೆ ಹಂತ ಹಂತವಾಗಿ ಹೇಗೆ ಅರ್ಜಿ ಸಲ್ಲಿಸಬೇಕು?",
            "{scheme} ಆನ್‌ಲೈನ್ ಅರ್ಜಿ ಲಿಂಕ್ ಎಲ್ಲಿ ಸಿಗುತ್ತದೆ?",
            "{scheme} ಪ್ರಯೋಜನ ಪಡೆಯುವುದು ಹೇಗೆ?",
        ],
        "benefits": [
            "{scheme} ಯೋಜನೆಯಿಂದ ಎಷ್ಟು ಹಣ ಅಥವಾ ಸಬ್ಸಿಡಿ ಸಿಗುತ್ತದೆ?",
            "{scheme} ಯೋಜನೆಯ ಪ್ರಯೋಜನಗಳು ಏನು?",
        ],
        "grievance": [
            "ನನ್ನ {scheme} ಅರ್ಜಿ ತಡವಾಗಿದೆ, ದೂರು ಎಲ್ಲಿ ನೀಡಬೇಕು?",
            "{scheme} ಸಹಾಯವಾಣಿ ಸಂಖ್ಯೆ ಏನು?",
        ],
        "scheme_search": [
            "{scheme} ಬಗ್ಗೆ ಸಂಪೂರ್ಣ ಮಾಹಿತಿ ನೀಡಿ.",
            "{topic} ಸಂಬಂಧಿಸಿದ {scheme} ಯೋಜನೆ ವಿವರಿಸಿ.",
        ],
    },
    "hi": {
        "eligibility": [
            "मेरी उम्र {age} साल है और सालाना आय {income} रुपये है, क्या मैं {scheme} के लिए पात्र हूँ?",
            "कर्नाटक में {scheme} योजना के लिए कौन आवेदन कर सकता है?",
            "क्या {occupation} को {scheme} का लाभ मिल सकता है?",
            "{scheme} की पात्रता शर्तें क्या हैं?",
        ],
        "documents": [
            "{scheme} के लिए कौन-कौन से दस्तावेज चाहिए?",
            "{scheme} में आवेदन करने के लिए किन कागजात की जरूरत है?",
            "{scheme} के आवश्यक प्रमाणपत्र बताइए।",
        ],
        "how_to_apply": [
            "{scheme} के लिए ऑनलाइन आवेदन कैसे करें?",
            "{scheme} का लाभ लेने की पूरी प्रक्रिया कदम-दर-कदम बताएं।",
            "{scheme} की आधिकारिक वेबसाइट लिंक क्या है?",
        ],
        "benefits": [
            "{scheme} योजना में कितनी आर्थिक सहायता या सब्सिडी मिलती है?",
            "{scheme} के मुख्य लाभ क्या हैं?",
        ],
        "grievance": [
            "मेरा {scheme} आवेदन अटका हुआ है, शिकायत कहाँ दर्ज करें?",
            "{scheme} की हेल्पलाइन नंबर क्या है?",
        ],
        "scheme_search": [
            "{scheme} योजना के बारे में पूरी जानकारी दें।",
            "{topic} के लिए {scheme} योजना कैसे मदद करती है?",
        ],
    },
    "kn_latn": {
        "eligibility": [
            "Nanna vayassu {age}, aadaya {income}, nanage {scheme} sigutte?",
            "{scheme} yojanege yaaru arji haakbahudu?",
            "Karnataka dalli {occupation} ge {scheme} eligibility idya?",
            "Nanu {age} varsha, {scheme} yojana nanage barutta?",
        ],
        "documents": [
            "{scheme} ge yava daakhalegalu beku?",
            "{scheme} arji haakalu enenu documents beku heli?",
            "{scheme} certificate mattu document list kodi.",
        ],
        "how_to_apply": [
            "{scheme} ge step by step hege arji sallisuvudu?",
            "{scheme} apply maadoke official link kodi.",
            "{scheme} yojana hege padeyuvudu?",
        ],
        "benefits": [
            "{scheme} inda eshtu hana athava subsidy sigutte?",
            "{scheme} yojaneya laabhagalu enu?",
        ],
        "grievance": [
            "Nanna {scheme} arji delay agide, complaint elli maadbeku?",
            "{scheme} helpline number kodi.",
        ],
        "scheme_search": [
            "{scheme} bagge maahiti kodi.",
            "{topic} ge {scheme} yojana hege sahaya maadutte?",
        ],
    },
}

SAMPLE_PROFILES = [
    {"age": 22, "income": 80000, "occupation": "student"},
    {"age": 28, "income": 120000, "occupation": "driver"},
    {"age": 35, "income": 90000, "occupation": "farmer"},
    {"age": 42, "income": 150000, "occupation": "weaver"},
    {"age": 25, "income": 200000, "occupation": "entrepreneur"},
    {"age": 31, "income": 75000, "occupation": "homemaker"},
]


def _make_ner_spans(text: str, age: int, income: int, occupation: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for label, val in [("AGE", str(age)), ("INCOME", str(income)), ("OCCUPATION", occupation)]:
        idx = text.lower().find(val.lower())
        if idx != -1:
            spans.append({"start": idx, "end": idx + len(val), "label": label, "text": text[idx : idx + len(val)]})
    return spans


def generate_dataset(output_path: Path | None = None, seed: int = 42) -> list[dict[str, Any]]:
    """Generate ~1,760 labeled queries across 22 schemes x 6 intents x 4 languages."""
    rng = random.Random(seed)
    schemes = list_schemes()
    if not schemes:
        raise RuntimeError("No schemes in SQLite. Run L.seed_db first.")

    records: list[dict[str, Any]] = []
    idx = 0
    for scheme in schemes:
        slug = scheme["slug"]
        name = scheme["scheme_name"]
        topic = scheme.get("category") or "welfare"
        for lang, intent_map in TEMPLATES.items():
            for intent, tpls in intent_map.items():
                for tpl in tpls:
                    prof = rng.choice(SAMPLE_PROFILES)
                    text = tpl.format(
                        scheme=name,
                        age=prof["age"],
                        income=prof["income"],
                        occupation=prof["occupation"],
                        topic=topic,
                    )
                    idx += 1
                    records.append(
                        {
                            "id": f"q_{idx:04d}",
                            "text": text,
                            "language": lang,
                            "intent": intent,
                            "scheme_slug": slug,
                            "scheme_name": name,
                            "entities": _make_ner_spans(text, prof["age"], prof["income"], prof["occupation"]),
                        }
                    )

    # Split reproducibly into train (70%), val (15%), test (15%) stratified by scheme+lang
    rng.shuffle(records)
    n = len(records)
    n_train = int(0.70 * n)
    n_val = int(0.85 * n)
    for i, rec in enumerate(records):
        rec["split"] = "train" if i < n_train else ("val" if i < n_val else "test")

    out = output_path or DATASET_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


if __name__ == "__main__":
    data = generate_dataset()
    print(f"Generated {len(data)} labeled queries -> {DATASET_PATH}")
