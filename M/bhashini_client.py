"""Bhashini ULCA + Dhruva REST client for STT, NMT Translation, and TTS (PPT architecture)."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"

BHASHINI_CONFIG_URL = "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
BHASHINI_INFERENCE_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"


def get_bhashini_credentials() -> dict[str, str]:
    """Load Bhashini ULCA / Dhruva keys from .env or environment."""
    vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}
    return {
        "userID": (vals.get("BHASHINI_USER_ID") or os.environ.get("BHASHINI_USER_ID") or "").strip(),
        "ulcaApiKey": (
            vals.get("BHASHINI_ULCA_API_KEY") or os.environ.get("BHASHINI_ULCA_API_KEY") or ""
        ).strip(),
        "inferenceApiKey": (
            vals.get("BHASHINI_INFERENCE_API_KEY")
            or os.environ.get("BHASHINI_INFERENCE_API_KEY")
            or ""
        ).strip(),
    }


class BhashiniClient:
    """Implements ULCA Pipeline Search + Dhruva Inference calls."""

    def is_configured(self) -> bool:
        creds = get_bhashini_credentials()
        return bool(creds["userID"] and creds["ulcaApiKey"])

    async def _discover_pipeline(self, task_configs: list[dict[str, Any]]) -> dict[str, Any]:
        creds = get_bhashini_credentials()
        headers = {
            "Content-Type": "application/json",
            "userID": creds["userID"],
            "ulcaApiKey": creds["ulcaApiKey"],
        }
        body = {
            "pipelineTasks": task_configs,
            "pipelineRequestConfig": {"pipelineId": "64392f96daac500b55c543cd"},
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(BHASHINI_CONFIG_URL, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()

    async def _infer(self, pipeline_cfg: dict[str, Any], tasks: list[dict[str, Any]], input_data: dict[str, Any]) -> dict[str, Any]:
        creds = get_bhashini_credentials()
        ep = pipeline_cfg.get("pipelineInferenceAPIEndPoint", {})
        callback_url = ep.get("callbackUrl") or BHASHINI_INFERENCE_URL
        inf_key = (
            creds["inferenceApiKey"]
            or (ep.get("inferenceApiKey") or {}).get("value")
            or ""
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": inf_key,
        }
        body = {"pipelineTasks": tasks, "inputData": input_data}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(callback_url, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()

    async def speech_to_text(self, audio_bytes: bytes, language: str = "en") -> dict[str, Any]:
        cfg = await self._discover_pipeline(
            [{"taskType": "asr", "config": {"language": {"sourceLanguage": language}}}]
        )
        service_id = cfg["pipelineResponseConfig"][0]["config"][0]["serviceId"]
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        tasks = [
            {
                "taskType": "asr",
                "config": {
                    "language": {"sourceLanguage": language},
                    "serviceId": service_id,
                    "audioFormat": "wav",
                    "samplingRate": 16000,
                },
            }
        ]
        res = await self._infer(cfg, tasks, {"audio": [{"audioContent": audio_b64}]})
        transcript = res["pipelineResponse"][0]["output"][0].get("source", "")
        return {"transcript": transcript.strip(), "language_code": language, "provider": "bhashini"}

    async def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or source_lang == target_lang:
            return text
        cfg = await self._discover_pipeline(
            [
                {
                    "taskType": "translation",
                    "config": {"language": {"sourceLanguage": source_lang, "targetLanguage": target_lang}},
                }
            ]
        )
        service_id = cfg["pipelineResponseConfig"][0]["config"][0]["serviceId"]
        tasks = [
            {
                "taskType": "translation",
                "config": {
                    "language": {"sourceLanguage": source_lang, "targetLanguage": target_lang},
                    "serviceId": service_id,
                },
            }
        ]
        res = await self._infer(cfg, tasks, {"input": [{"source": text}]})
        return res["pipelineResponse"][0]["output"][0].get("target", text).strip()

    async def text_to_speech(self, text: str, language: str = "en") -> dict[str, Any]:
        cfg = await self._discover_pipeline(
            [{"taskType": "tts", "config": {"language": {"sourceLanguage": language}}}]
        )
        service_id = cfg["pipelineResponseConfig"][0]["config"][0]["serviceId"]
        tasks = [
            {
                "taskType": "tts",
                "config": {
                    "language": {"sourceLanguage": language},
                    "serviceId": service_id,
                    "gender": "female",
                },
            }
        ]
        res = await self._infer(cfg, tasks, {"input": [{"source": text[:1500]}]})
        audio_b64 = res["pipelineResponse"][0]["audio"][0].get("audioContent", "")
        return {"audio_base64": audio_b64, "mime_type": "audio/wav", "provider": "bhashini"}
