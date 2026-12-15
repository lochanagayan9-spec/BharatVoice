"""Pydantic request and response models for the BharatVoice FastAPI backend."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class ProfileData(BaseModel):
    name: str | None = ""
    age: int | str | None = None
    income: int | str | None = None
    sex: str | None = ""
    nationality: str | None = ""
    state: str | None = ""
    address: str | None = ""
    occupation: str | None = ""
    study_level: str | None = ""
    category: str | None = ""
    is_bpl: bool | None = None


class SessionUpdateRequest(BaseModel):
    language: str | None = None
    initial_query: str | None = None
    profile: ProfileData | None = None
    selected_scheme_slug: str | None = None
    current_step: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str
    language: str | None = None
    speak_response: bool = False


class TTSRequest(BaseModel):
    text: str
    language: str = "en"


class VoiceExtractRequest(BaseModel):
    field_name: str
    transcript: str
    language: str = "en"
    current_profile: dict[str, Any] = Field(default_factory=dict)
