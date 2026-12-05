from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from threading import Lock

from app.core.config import settings

logger = logging.getLogger(__name__)

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".webm", ".mp3", ".m4a", ".ogg", ".mp4"}


class STTService:
    """Lazy-loaded Faster-Whisper speech-to-text service."""

    def __init__(self) -> None:
        self._model = None
        self._load_lock = Lock()
        self._inference_lock = Lock()

    def _get_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from faster_whisper import WhisperModel

                    logger.info(
                        "[STT] Loading Faster-Whisper model=%s device=%s compute_type=%s",
                        settings.STT_MODEL_SIZE,
                        settings.STT_DEVICE,
                        settings.STT_COMPUTE_TYPE,
                    )
                    self._model = WhisperModel(
                        settings.STT_MODEL_SIZE,
                        device=settings.STT_DEVICE,
                        compute_type=settings.STT_COMPUTE_TYPE,
                    )
                    logger.info("[STT] Faster-Whisper model ready")
        return self._model

    def transcribe(self, audio_bytes: bytes, filename: str) -> dict:
        if not audio_bytes:
            raise ValueError("Audio file is empty.")

        extension = Path(filename or "recording.webm").suffix.lower()
        if extension not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                "Unsupported audio format. Use WAV, WebM, MP3, M4A, OGG, or MP4."
            )

        model = self._get_model()
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=extension,
                delete=False,
            ) as temp_file:
                temp_file.write(audio_bytes)
                temp_path = temp_file.name

            with self._inference_lock:
                segments, info = model.transcribe(
                    temp_path,
                    beam_size=5,
                    vad_filter=True,
                )
                transcript = " ".join(
                    segment.text.strip()
                    for segment in segments
                    if segment.text.strip()
                ).strip()

            return {
                "transcript": transcript,
                "language": info.language,
                "language_probability": info.language_probability,
            }
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


stt_service = STTService()
