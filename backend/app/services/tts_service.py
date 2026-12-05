from __future__ import annotations

import io
import logging
import wave
from pathlib import Path
from threading import Lock

from app.core.config import settings

logger = logging.getLogger(__name__)


class TTSService:
    """Lazy-loaded local Piper text-to-speech service."""

    def __init__(self) -> None:
        self._voice = None
        self._load_lock = Lock()
        self._inference_lock = Lock()

    @property
    def model_path(self) -> Path:
        configured_path = Path(settings.TTS_MODEL_PATH)
        if configured_path.is_absolute():
            return configured_path
        return Path(__file__).resolve().parents[2] / configured_path

    @property
    def model_available(self) -> bool:
        model_path = self.model_path
        return model_path.is_file() and Path(f"{model_path}.json").is_file()

    def _get_voice(self):
        if self._voice is None:
            with self._load_lock:
                if self._voice is None:
                    model_path = self.model_path
                    config_path = Path(f"{model_path}.json")
                    if not model_path.is_file() or not config_path.is_file():
                        raise FileNotFoundError(
                            "Piper voice files are missing. Download "
                            f"{settings.TTS_DEFAULT_VOICE} into the configured voices directory."
                        )

                    from piper import PiperVoice

                    logger.info("[TTS] Loading Piper voice model=%s", model_path)
                    self._voice = PiperVoice.load(str(model_path))
                    logger.info("[TTS] Piper voice ready")
        return self._voice

    def generate_audio(self, text: str, voice: str | None = None) -> bytes:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Text cannot be empty.")

        if voice and voice != settings.TTS_DEFAULT_VOICE:
            raise ValueError(
                "This Piper configuration uses one voice. "
                f"Configured voice: {settings.TTS_DEFAULT_VOICE}."
            )

        piper_voice = self._get_voice()
        output = io.BytesIO()

        # Serialize inference because the local ONNX session is shared by requests.
        with self._inference_lock:
            with wave.open(output, "wb") as wav_file:
                piper_voice.synthesize_wav(cleaned_text, wav_file)

        audio_bytes = output.getvalue()
        if not audio_bytes:
            raise RuntimeError("Piper did not generate any audio.")
        return audio_bytes


tts_service = TTSService()
