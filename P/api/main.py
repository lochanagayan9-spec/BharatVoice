"""FastAPI server wiring M (Speech/IndicLID), L (SQLite/FAISS), and N (MuRIL/Eligibility/AutoFill)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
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
    # Probe Sarvam quota & pre-warm Faster-Whisper in background so first mic/voice click is instant
    import asyncio
    import threading

    def _prewarm():
        try:
            services.intent_clf.predict("scholarship scheme")
            services.matcher.match("vidyasiri", max_results=1)
            services.lang.local_stack._get_whisper("base")
        except Exception:
            pass

    threading.Thread(target=_prewarm, daemon=True).start()
    if services.lang.active_provider() == "sarvam":
        asyncio.create_task(services.lang.probe_sarvam_quota())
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

    # If user shared personal profile details (age/income/sex/occupation) without naming a scheme,
    # recommend their top matching eligible schemes rather than triggering an empty fallback.
    if not retrieved and extracted and any(k in extracted for k in ("age", "income", "sex", "occupation", "category")):
        ranked = rank_schemes_for_profile(sess["profile"], list_schemes())
        retrieved = [
            s for s in ranked if s.get("eligibility_result", {}).get("status") != "not_eligible"
        ][:2]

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


@app.websocket("/api/speech/stt/ws")
async def speech_to_text_ws(websocket: WebSocket, language: str = "en") -> None:
    """Proxy live 16kHz linear16 PCM frames from browser to Sarvam saaras:v4 Realtime WebSocket."""
    await websocket.accept()
    if services.lang.active_provider() != "sarvam":
        await websocket.send_json({"event": "fallback", "reason": "sarvam_inactive"})
        await websocket.close()
        return

    import websockets

    try:
        ws_url, headers = services.lang.sarvam.realtime_ws_config(language=language)
    except Exception as exc:
        await websocket.send_json({"event": "fallback", "reason": str(exc)})
        await websocket.close()
        return

    try:
        async with websockets.connect(ws_url, additional_headers=headers) as sarvam_ws:
            stop_requested = False

            async def forward_browser_audio() -> None:
                nonlocal stop_requested
                while True:
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        stop_requested = True
                        break
                    if msg.get("bytes"):
                        b64 = base64.b64encode(msg["bytes"]).decode("ascii")
                        await sarvam_ws.send(json.dumps({"event": "audio_input", "audio": b64}))
                    elif msg.get("text"):
                        data = json.loads(msg["text"])
                        if data.get("event") == "stop":
                            stop_requested = True
                            # Send short silence tail + flush so Sarvam VAD emits final transcript promptly
                            silence = base64.b64encode(b"\x00" * 3200).decode("ascii")
                            for _ in range(4):
                                await sarvam_ws.send(json.dumps({"event": "audio_input", "audio": silence}))
                            await sarvam_ws.send(json.dumps({"event": "flush"}))
                            break

            async def forward_sarvam_events() -> None:
                async for raw in sarvam_ws:
                    ev = json.loads(raw)
                    ev_type = ev.get("event")
                    if ev_type in ("transcript.partial", "transcript.final"):
                        txt = (ev.get("text") or ev.get("transcript") or "").strip()
                        await websocket.send_json({"event": ev_type, "text": txt})
                        if ev_type == "transcript.final" and stop_requested:
                            break
                    elif ev_type == "error":
                        await websocket.send_json({"event": "error", "detail": ev})
                        break

            t_in = asyncio.create_task(forward_browser_audio())
            t_out = asyncio.create_task(forward_sarvam_events())
            done, pending = await asyncio.wait({t_in, t_out}, return_when=asyncio.FIRST_COMPLETED)
            # If browser stopped first, give Sarvam up to 2.5s to emit final transcript
            if t_in in done and not t_out.done():
                try:
                    await asyncio.wait_for(t_out, timeout=2.5)
                except asyncio.TimeoutError:
                    pass
            for p in pending:
                p.cancel()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Sarvam Realtime WS error (%s); signaling fallback", exc)
        try:
            await websocket.send_json({"event": "fallback", "reason": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/api/speech/tts")
async def text_to_speech(req: TTSRequest) -> dict[str, Any]:
    return await services.lang.text_to_speech(req.text, language=req.language)


@app.post("/api/voice-field")
async def parse_voice_field(req: VoiceExtractRequest) -> dict[str, Any]:
    """Extract a clean value for a single basic intake question spoken by voice."""
    raw = (req.transcript or "").strip()
    if not raw:
        return {"value": ""}

    field = req.field_name
    # Fast local extraction for name & address without slow external translation roundtrips
    if field == "name":
        cleaned = re.sub(
            r"^(?:my name is|i am|this is|ನನ್ನ ಹೆಸರು|मेरा नाम)\s+", "", raw, flags=re.I
        ).strip(" .!?।,")
        return {"value": cleaned or raw.strip(" .!?।,"), "transcript": raw}

    if field == "address":
        cleaned = re.sub(
            r"^(?:i live in|from|address is|ನನ್ನ ವಿಳಾಸ|मेरा पता)\s+", "", raw, flags=re.I
        ).strip(" .!?।,")
        return {"value": cleaned or raw.strip(" .!?।,"), "transcript": raw}

    detected = services.lang.detect_language(raw, fallback_language=req.language)
    # Only translate non-ASCII Indic text when extracting numeric/categorical fields
    has_non_ascii = not raw.isascii()
    normalized = (
        await services.lang.normalize_for_nlp(raw, detected)
        if has_non_ascii or detected.get("is_romanized")
        else raw
    )
    ents = services.ner.extract(f"{raw} {normalized}")

    val: Any = raw
    if field == "age":
        if "age" in ents:
            val = str(ents["age"])
        else:
            parsed = _parse_indian_number(normalized)
            val = str(parsed) if (parsed is not None and 0 < parsed <= 110) else ""
    elif field == "income":
        if "income" in ents:
            val = str(ents["income"])
        else:
            parsed = _parse_indian_number(normalized)
            val = str(parsed) if parsed is not None else (re.sub(r"[^\d]", "", raw) or "")
    elif field == "state":
        val = ents.get("state") or normalized.strip(" .")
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
