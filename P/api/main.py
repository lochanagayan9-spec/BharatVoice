"""FastAPI server wiring M (Speech/IndicLID), L (SQLite/FAISS), and N (MuRIL/Eligibility/AutoFill)."""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from L.db import (
    add_chat_message,
    get_or_create_session,
    get_scheme,
    init_db,
    list_schemes,
    update_session,
)
from L.faiss_retriever import FaissSchemeRetriever
from L.scheme_matcher import SchemeMatcher
from L.seed_db import seed_database
from M.language_pipeline import LanguagePipeline
from N.autofill_engine import build_autofilled_form
from N.eligibility_engine import evaluate_scheme, rank_schemes_for_profile
from N.muril_intent import MurilIntentClassifier
from N.muril_ner import MurilEntityExtractor, _parse_indian_number
from N.responder import GroundedResponder
from P.api.schemas import ChatRequest, SessionUpdateRequest, TTSRequest, VoiceExtractRequest

logger = logging.getLogger(__name__)

UI_DIST_DIR = Path(__file__).resolve().parent.parent / "ui" / "dist"


class AppServices:
    def __init__(self) -> None:
        self.lang = LanguagePipeline()
        self.retriever = FaissSchemeRetriever()
        self.matcher = SchemeMatcher()
        self.intent_clf = MurilIntentClassifier()
        self.ner = MurilEntityExtractor()
        self.responder = GroundedResponder(self.lang)


services = AppServices()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not list_schemes():
        seed_database()
    # Pre-warm Faster-Whisper in a background thread so the first mic click responds immediately
    import threading

    def _prewarm():
        try:
            services.lang.local_stack._get_whisper("base")
        except Exception:
            pass

    threading.Thread(target=_prewarm, daemon=True).start()
    yield


app = FastAPI(title="BharatVoice API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "schemes_count": len(list_schemes()),
        **services.lang.provider_status(),
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    sess = get_or_create_session(session_id)
    ranked = rank_schemes_for_profile(sess["profile"], list_schemes())
    top_slug = sess["selected_scheme_slug"] or (ranked[0]["slug"] if ranked else "")
    autofill = None
    if top_slug:
        scheme = get_scheme(top_slug)
        if scheme:
            autofill = build_autofilled_form(sess["profile"], scheme)
    return {
        "session": sess,
        "recommended_schemes": ranked,
        "autofill": autofill,
    }


@app.put("/api/session/{session_id}")
async def save_session(session_id: str, body: SessionUpdateRequest) -> dict[str, Any]:
    profile_dict = body.profile.model_dump(exclude_none=True) if body.profile else None
    sess = update_session(
        session_id,
        language=body.language,
        initial_query=body.initial_query,
        profile=profile_dict,
        selected_scheme_slug=body.selected_scheme_slug,
        current_step=body.current_step,
    )
    ranked = rank_schemes_for_profile(sess["profile"], list_schemes())
    lang = sess.get("language") or "en"
    if lang in ("kn", "hi"):
        import asyncio

        top_localized = await asyncio.gather(
            *(services.responder.localize_scheme(s, lang) for s in ranked[:5])
        )
        localized_top = list(top_localized) + ranked[5:]
    else:
        localized_top = ranked

    chosen_slug = sess["selected_scheme_slug"] or (localized_top[0]["slug"] if localized_top else "")
    autofill = None
    if chosen_slug:
        scheme = get_scheme(chosen_slug)
        if scheme:
            autofill = build_autofilled_form(sess["profile"], scheme)

    return {
        "session": sess,
        "recommended_schemes": localized_top,
        "autofill": autofill,
    }


@app.get("/api/schemes")
async def get_all_schemes(session_id: str | None = None, lang: str = "en") -> dict[str, Any]:
    schemes = list_schemes()
    profile: dict[str, Any] = {}
    if session_id:
        profile = get_or_create_session(session_id).get("profile", {})
    ranked = rank_schemes_for_profile(profile, schemes)
    if lang in ("kn", "hi"):
        out = []
        for idx, s in enumerate(ranked):
            out.append(await services.responder.localize_scheme(s, lang) if idx < 5 else s)
        return {"schemes": out}
    return {"schemes": ranked}


@app.get("/api/schemes/{slug}")
async def get_single_scheme(slug: str, session_id: str | None = None, lang: str = "en") -> dict[str, Any]:
    scheme = get_scheme(slug)
    if not scheme:
        raise HTTPException(status_code=404, detail="Scheme not found")
    profile: dict[str, Any] = {}
    if session_id:
        profile = get_or_create_session(session_id).get("profile", {})
    scheme["eligibility_result"] = evaluate_scheme(profile, scheme)
    if lang in ("kn", "hi"):
        scheme = await services.responder.localize_scheme(scheme, lang)
    autofill = build_autofilled_form(profile, scheme)
    return {"scheme": scheme, "autofill": autofill}


@app.post("/api/autofill/{slug}")
async def autofill_scheme(slug: str, body: SessionUpdateRequest) -> dict[str, Any]:
    scheme = get_scheme(slug)
    if not scheme:
        raise HTTPException(status_code=404, detail="Scheme not found")
    profile = body.profile.model_dump(exclude_none=True) if body.profile else {}
    return {"autofill": build_autofilled_form(profile, scheme)}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    sess = get_or_create_session(req.session_id)
    user_text = (req.message or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # 1. Detect language with IndicLID (supports English, Kannada, Hindi, Romanized Kannada)
    fallback_lang = req.language or sess.get("language") or "en"
    detected = services.lang.detect_language(user_text, fallback_language=fallback_lang)
    reply_lang = detected["language"]
    if reply_lang not in ("en", "kn", "hi"):
        reply_lang = fallback_lang if fallback_lang in ("en", "kn", "hi") else "en"

    # 2. Normalize Romanized/regional query for NLP + extract profile entities for auto-fill
    normalized_text = await services.lang.normalize_for_nlp(user_text, detected)
    extracted = services.ner.extract(user_text)
    if normalized_text != user_text:
        extracted_norm = services.ner.extract(normalized_text)
        for k, v in extracted_norm.items():
            extracted.setdefault(k, v)

    if extracted:
        sess = update_session(req.session_id, language=reply_lang, profile=extracted)
    else:
        sess = update_session(req.session_id, language=reply_lang)

    add_chat_message(req.session_id, "user", user_text, reply_lang)

    # 3. Classify intent using MuRIL + isolate ONLY the scheme(s) mentioned/asked by the user
    intent_res = services.intent_clf.predict(user_text)
    combined_query = f"{user_text} {normalized_text}".strip() if normalized_text and normalized_text != user_text else user_text
    match_out = services.matcher.match(combined_query, max_results=2)
    retrieved = match_out["schemes"]

    # 4. Build verified grounded response in the exact same language
    resp = await services.responder.build_response(
        user_text=user_text,
        target_lang=reply_lang,
        intent=intent_res["intent"],
        retrieved_schemes=retrieved,
        profile=sess["profile"],
    )

    if resp["schemes"] and reply_lang in ("kn", "hi"):
        import asyncio

        resp["schemes"] = list(
            await asyncio.gather(
                *(services.responder.localize_scheme(s, reply_lang) for s in resp["schemes"])
            )
        )

    top_slug = resp["schemes"][0]["slug"] if resp["schemes"] else ""
    if top_slug:
        sess = update_session(req.session_id, selected_scheme_slug=top_slug)

    autofill = None
    if top_slug:
        sc = get_scheme(top_slug)
        if sc:
            autofill = build_autofilled_form(sess["profile"], sc)

    audio_payload: dict[str, Any] | None = None
    if req.speak_response:
        audio_payload = await services.lang.text_to_speech(resp["reply"], language=reply_lang)

    assistant_payload = {
        "schemes": resp["schemes"],
        "source_url": resp["source_url"],
        "fallback_url": resp["fallback_url"],
        "fallback_used": resp["fallback_used"],
        "date_fetched": resp["date_fetched"],
        "extracted_entities": extracted,
    }
    add_chat_message(req.session_id, "assistant", resp["reply"], reply_lang, assistant_payload)

    return {
        "reply": resp["reply"],
        "language": reply_lang,
        "extracted_entities": extracted,
        "schemes": resp["schemes"],
        "source_url": resp["source_url"],
        "fallback_url": resp["fallback_url"],
        "fallback_used": resp["fallback_used"],
        "date_fetched": resp["date_fetched"],
        "autofill": autofill,
        "session": get_or_create_session(req.session_id),
        "audio": audio_payload,
    }


@app.post("/api/speech/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language: str = Form("en"),
) -> dict[str, Any]:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    return await services.lang.speech_to_text(
        audio_bytes,
        filename=file.filename or "audio.webm",
        language=language,
        content_type=file.content_type or "audio/webm",
    )


@app.post("/api/speech/tts")
async def text_to_speech(req: TTSRequest) -> dict[str, Any]:
    return await services.lang.text_to_speech(req.text, language=req.language)


@app.post("/api/voice-field")
async def parse_voice_field(req: VoiceExtractRequest) -> dict[str, Any]:
    """Extract a clean value for a single basic intake question spoken by voice."""
    raw = (req.transcript or "").strip()
    if not raw:
        return {"value": ""}
    detected = services.lang.detect_language(raw, fallback_language=req.language)
    normalized = await services.lang.normalize_for_nlp(raw, detected)
    ents = services.ner.extract(f"{raw} {normalized}")

    field = req.field_name
    val: Any = raw
    if field == "name":
        val = ents.get("name") or re.sub(r"^(?:my name is|i am|ನನ್ನ ಹೆಸರು|मेरा नाम)\s+", "", raw, flags=re.I).strip(" .")
    elif field == "age":
        if "age" in ents:
            val = str(ents["age"])
        else:
            m = re.search(r"\d{1,3}", raw)
            val = m.group(0) if m else raw
    elif field == "income":
        if "income" in ents:
            val = str(ents["income"])
        else:
            parsed = _parse_indian_number(normalized)
            val = str(parsed) if parsed is not None else re.sub(r"[^\d]", "", raw) or raw
    elif field == "state":
        val = ents.get("state") or normalized.strip(" .")
    elif field == "address":
        val = ents.get("address") or raw.strip(" .")
    elif field == "occupation":
        val = ents.get("occupation") or normalized.strip(" .")

    return {"value": str(val).strip(), "transcript": raw}


# Serve production React build when present
if UI_DIST_DIR.exists():
    assets_dir = UI_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        candidate = UI_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(UI_DIST_DIR / "index.html"))
