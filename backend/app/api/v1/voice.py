from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.services.stt_service import stt_service
from app.services.tts_service import tts_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["Local Voice Interview"])
MAX_AUDIO_BYTES = settings.VOICE_MAX_AUDIO_SIZE_MB * 1024 * 1024


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    voice: str | None = Field(default=None, min_length=2, max_length=64)


@router.get("/health")
async def voice_health():
    """Report configured local voice models without loading them into memory."""
    return {
        "success": True,
        "tts": {
            "provider": "piper",
            "voice": settings.TTS_DEFAULT_VOICE,
            "model_path": str(tts_service.model_path),
            "model_available": tts_service.model_available,
        },
        "stt": {
            "provider": "faster-whisper",
            "model": settings.STT_MODEL_SIZE,
            "device": settings.STT_DEVICE,
            "compute_type": settings.STT_COMPUTE_TYPE,
        },
        "max_audio_size_mb": settings.VOICE_MAX_AUDIO_SIZE_MB,
    }


@router.post("/speak")
async def speak_text(request: SpeakRequest):
    """Convert interviewer text into a WAV audio response using local Piper TTS."""
    try:
        audio_bytes = await run_in_threadpool(
            tts_service.generate_audio,
            request.text,
            request.voice,
        )
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": 'inline; filename="interviewer.wav"'},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("[TTS] Speech generation failed")
        raise HTTPException(
            status_code=503,
            detail="Text-to-speech is unavailable. Check Piper installation and the configured voice model files.",
        )


@router.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """Transcribe candidate audio; submit the returned text to the interview answer endpoint."""
    filename = audio.filename or "recording.webm"
    content_type = (audio.content_type or "").lower().split(";", 1)[0].strip()
    allowed_content_types = {
        "audio/wav",
        "audio/x-wav",
        "audio/webm",
        "audio/ogg",
        "audio/mpeg",
        "audio/mp4",
        "video/webm",
        "application/octet-stream",
    }
    if content_type and content_type not in allowed_content_types:
        raise HTTPException(status_code=415, detail="Unsupported audio content type.")

    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Audio must be {settings.VOICE_MAX_AUDIO_SIZE_MB} MB or smaller.",
            )
        result = await run_in_threadpool(
            stt_service.transcribe,
            audio_bytes,
            filename,
        )
        if not result["transcript"]:
            raise HTTPException(
                status_code=422,
                detail="No speech was detected. Please record your answer again.",
            )
        return {"success": True, **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception("[STT] Audio transcription failed")
        raise HTTPException(
            status_code=503,
            detail="Speech recognition is unavailable. Check Faster-Whisper and FFmpeg/audio decoding support.",
        )
    finally:
        await audio.close()
