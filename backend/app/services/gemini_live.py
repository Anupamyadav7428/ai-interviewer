from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from google import genai

from app.core.config import settings


logger = logging.getLogger(__name__)


def _create_token_sync() -> str:
    """Create a Gemini Live ephemeral token using Google's supported SDK."""
    now = datetime.now(timezone.utc)
    client = genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options={"api_version": "v1alpha"},
    )
    try:
        token = client.auth_tokens.create(
            config={
                "uses": 1,
                "expire_time": (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
                "new_session_expire_time": (now + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
            }
        )
        if not token.name:
            raise RuntimeError("Google GenAI SDK did not return an ephemeral token.")
        return token.name
    finally:
        client.close()


async def create_ephemeral_live_token() -> str:
    """Create a short-lived token without blocking the FastAPI event loop."""
    try:
        return await asyncio.to_thread(_create_token_sync)
    except Exception:
        logger.exception("[GEMINI_LIVE] Google GenAI SDK token creation failed")
        raise
