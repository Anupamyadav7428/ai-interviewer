from __future__ import annotations

import io
import logging
from threading import Lock

import numpy as np
import soundfile as sf

from app.core.config import settings

logger = logging.getLogger(__name__)


class TTSService:
    """Lazy-loaded Kokoro text-to-speech service."""

    def __init__(self) -> None:
        self._pipeline = None
        self._load_lock = Lock()
        self._inference_lock = Lock()

    def _get_pipeline(self):
        if self._pipeline is None:
            with self._load_lock:
                if self._pipeline is None:
                    from kokoro import KPipeline

                    logger.info(
                        "[TTS] Loading Kokoro pipeline lang_code=%s",
                        settings.TTS_LANG_CODE,
                    )
                    self._pipeline = KPipeline(lang_code=settings.TTS_LANG_CODE)
                    logger.info("[TTS] Kokoro pipeline ready")
        return self._pipeline

    def generate_audio(self, text: str, voice: str | None = None) -> bytes:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Text cannot be empty.")

        selected_voice = voice or settings.TTS_DEFAULT_VOICE
        pipeline = self._get_pipeline()
        audio_chunks = []

        # Serialize inference to avoid concurrent requests competing for local resources.
        with self._inference_lock:
            for _, _, audio in pipeline(
                cleaned_text,
                voice=selected_voice,
                speed=1.0,
            ):
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                audio_chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))

        if not audio_chunks:
            raise RuntimeError("Kokoro did not generate any audio.")

        combined_audio = np.concatenate(audio_chunks)
        output = io.BytesIO()
        sf.write(output, combined_audio, 24000, format="WAV")
        return output.getvalue()


tts_service = TTSService()
