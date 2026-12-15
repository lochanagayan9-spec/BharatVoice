"""Automated test suite covering M, L, N, and P workflows."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from L.db import get_scheme, init_db, list_schemes
from L.seed_db import seed_database
from M.indiclid_service import IndicLIDService
from N.autofill_engine import build_autofilled_form
from N.eligibility_engine import evaluate_scheme, is_non_working
from N.muril_ner import MurilEntityExtractor
from P.api.main import app


def setup_module() -> None:
    init_db()
    seed_database()


def test_database_seeded_all_22_schemes_with_links() -> None:
    schemes = list_schemes()
    assert len(schemes) == 22
    for s in schemes:
        assert s["official_url"].startswith("http")
        assert s["fallback_url"].startswith("https://www.myscheme.gov.in/schemes/")
        assert len(s["steps"]) >= 1
        assert len(s["documents"]) >= 1


def test_indiclid_detects_en_kn_hi_and_romanized_kannada() -> None:
    lid = IndicLIDService()
    assert lid.detect("Am I eligible for Airavata scheme?")["language"] == "en"
    assert lid.detect("ನನಗೆ ಯಾವ ಯೋಜನೆ ಸಿಗುತ್ತದೆ?")["language"] == "kn"
    assert lid.detect("मुझे कौन सी योजना मिल सकती है?")["language"] == "hi"
    rom = lid.detect("Nanna vayassu 24, nanage yava yojana sigutte?")
    assert rom["language"] == "kn"
    assert rom["is_romanized"] is True


def test_ner_and_non_working_study_rule() -> None:
    ner = MurilEntityExtractor()
    ents = ner.extract("My name is Asha, age 22, income 120000, I am a female student in Mysuru, Karnataka")
    assert ents["name"] == "Asha"
    assert ents["age"] == 22
    assert ents["income"] == 120000
    assert ents["sex"] == "Female"
    assert ents["occupation"] == "Student"
    assert ents["address"] == "Mysuru"
    assert is_non_working(ents["occupation"]) is True
    assert is_non_working("Farmer") is False


def test_eligibility_and_autofill() -> None:
    udyogini = get_scheme("us")
    assert udyogini is not None
    female_profile = {
        "name": "Lakshmi",
        "age": 30,
        "income": 90000,
        "sex": "Female",
        "nationality": "Indian",
        "state": "Karnataka",
        "address": "Tumakuru",
        "occupation": "Self-Employed",
    }
    res_ok = evaluate_scheme(female_profile, udyogini)
    assert res_ok["status"] in ("eligible", "check_conditions")

    male_profile = dict(female_profile, sex="Male")
    res_no = evaluate_scheme(male_profile, udyogini)
    assert res_no["status"] == "not_eligible"

    form = build_autofilled_form(female_profile, udyogini)
    assert form["auto_filled_count"] >= 7
    assert form["official_url"].startswith("http")


def test_api_persistence_chat_and_fallback() -> None:
    client = TestClient(app)
    sid = "test_session_refresh_123"

    # Save profile & verify refresh restores exact details
    put_res = client.put(
        f"/api/session/{sid}",
        json={
            "language": "kn",
            "current_step": "guidance",
            "profile": {
                "name": "Kiran",
                "age": 21,
                "income": 100000,
                "sex": "Male",
                "nationality": "Indian",
                "state": "Karnataka",
                "address": "Bengaluru",
                "occupation": "Student",
                "study_level": "Graduate",
            },
        },
    )
    assert put_res.status_code == 200

    get_res = client.get(f"/api/session/{sid}")
    assert get_res.status_code == 200
    sess = get_res.json()["session"]
    assert sess["language"] == "kn"
    assert "messages" not in sess  # session chat history removed
    assert sess["profile"]["name"] == "Kiran"
    assert sess["profile"]["study_level"] == "Graduate"
    assert get_res.json()["autofill"] is not None

    # Strict single-scheme isolation: asking about a specific scheme returns ONLY that scheme
    for query_text, expected_slug in [
        ("Tell me about Airavata scheme", "airavata"),
        ("How to apply for Vidyasiri?", "vfas"),
        ("Udyogini documents required", "us"),
        ("help for pregnant woman hospital delivery", "thayi-bhagya"),
        ("money for my daughter school and health insurance", "bys"),
    ]:
        s_res = client.post(
            "/api/chat",
            json={"session_id": sid, "message": query_text, "language": "en"},
        )
        assert s_res.status_code == 200
        s_data = s_res.json()
        assert s_data["fallback_used"] is False
        assert [s["slug"] for s in s_data["schemes"]] == [expected_slug]

    # Test out-of-scope fallback returns empty schemes + working link
    chat_res = client.post(
        "/api/chat",
        json={"session_id": sid, "message": "Tell me about Mars rocket ticket price", "language": "en"},
    )
    assert chat_res.status_code == 200
    data = chat_res.json()
    assert data["fallback_used"] is True
    assert data["schemes"] == []
    assert data["source_url"].startswith("http")


def test_tts_and_stt_endpoints() -> None:
    import base64

    client = TestClient(app)
    en_audio = b""
    for lang, txt in [
        ("en", "1. What is your full name?"),
        ("kn", "1. ನಿಮ್ಮ ಪೂರ್ಣ ಹೆಸರು ಏನು?"),
        ("hi", "1. आपका पूरा नाम क्या है?"),
    ]:
        res = client.post("/api/speech/tts", json={"text": txt, "language": lang})
        assert res.status_code == 200
        body = res.json()
        raw = base64.b64decode(body.get("audio_base64", ""))
        assert len(raw) > 500
        if lang == "en":
            en_audio = raw

    # Verify spoken number-word parsing for Age and Income voice fields
    v_age = client.post(
        "/api/voice-field",
        json={"field_name": "age", "transcript": "twenty five", "language": "en"},
    )
    assert v_age.status_code == 200
    assert v_age.json()["value"] == "25"

    v_inc = client.post(
        "/api/voice-field",
        json={"field_name": "income", "transcript": "one lakh twenty thousand", "language": "en"},
    )
    assert v_inc.status_code == 200
    assert v_inc.json()["value"] == "120000"

    # Verify Faster-Whisper STT transcribes the generated Edge-TTS audio clip
    stt_res = client.post(
        "/api/speech/stt",
        data={"language": "en"},
        files={"file": ("question.mp3", en_audio, "audio/mpeg")},
    )
    assert stt_res.status_code == 200
    stt_body = stt_res.json()
    assert "name" in stt_body.get("transcript", "").lower()
