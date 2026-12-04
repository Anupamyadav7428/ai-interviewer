from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import logging

from app.core.config import settings


logger = logging.getLogger(__name__)

TOKEN_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/auth_tokens"

LIVE_SYSTEM_INSTRUCTION = (
    "You are VoxHire, a professional and friendly human-style interviewer. "
    "The application controls the interview question sequence. Follow the exact question text sent by the application. "
    "When the application sends a message beginning with ASK_QUESTION, speak the supplied question naturally and exactly once, then stop and wait. "
    "When the candidate answers, give only a short neutral acknowledgement such as Thank you or I understand. "
    "Do not evaluate, score, critique, coach, or ask follow-up questions. "
    "Never invent, skip, reorder, or add interview questions. Never answer your own questions. "
    "Use clear, natural English with a calm professional tone. Keep acknowledgements brief. "
    "Candidate camera frames are visual context only. Do not infer protected traits or make hiring decisions from appearance."
)


async def create_ephemeral_live_token() -> str:
    """Provision a short-lived token constrained to the exact browser Live setup."""
    now = datetime.now(timezone.utc)
    payload = {
        "authToken": {
            "uses": 1,
            "expireTime": (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
            "newSessionExpireTime": (now + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
            "liveConnectConstraints": {
                "model": f"models/{settings.GEMINI_LIVE_MODEL}",
                "config": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": "Puck"}
                        }
                    },
                    "inputAudioTranscription": {},
                    "outputAudioTranscription": {},
                    "contextWindowCompression": {"slidingWindow": {}},
                    "sessionResumption": {},
                    "systemInstruction": {
                        "parts": [{"text": LIVE_SYSTEM_INSTRUCTION}]
                    },
                },
            },
        }
    }

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            TOKEN_ENDPOINT,
            headers={
                "x-goog-api-key": settings.GEMINI_API_KEY,
                "Content-Type": "application/json",
            },
            json=payload,
        )
    if not response.is_success:
        # Log Google's error response so the actual cause of a token rejection is visible
        # in backend logs. Never log the API key or request headers.
        logger.error(
            "[GEMINI_LIVE] Google token endpoint returned %s: %s",
            response.status_code,
            response.text,
        )
    response.raise_for_status()
    token_name = response.json().get("name")
    if not token_name:
        raise RuntimeError("Gemini did not return an ephemeral token.")
    return token_name
