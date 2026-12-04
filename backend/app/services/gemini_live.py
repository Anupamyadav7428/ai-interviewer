from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from app.core.config import settings


TOKEN_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/auth_tokens"


async def create_ephemeral_live_token() -> str:
    """Provision a short-lived token constrained to this app's Live model."""
    now = datetime.now(timezone.utc)
    payload = {
        "uses": 1,
        "expireTime": (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
        "newSessionExpireTime": (now + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
        "bidiGenerateContentSetup": {
            "model": f"models/{settings.GEMINI_LIVE_MODEL}",
            "sessionResumption": {},
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}},
            },
            "contextWindowCompression": {"slidingWindow": {}},
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        },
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
    response.raise_for_status()
    token_name = response.json().get("name")
    if not token_name:
        raise RuntimeError("Gemini did not return an ephemeral token.")
    return token_name
