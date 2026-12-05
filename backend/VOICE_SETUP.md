# Local voice setup

The interview backend uses local Piper text-to-speech and Faster-Whisper speech-to-text. Ollama remains the language model provider.

## Install dependencies

From the `backend` directory with the Python 3.12 virtual environment activated:

```powershell
python -m pip install -r requirements.txt
```

## Download the Piper voice

The model is not committed to Git because it is a separate model asset (about 63 MB).

```powershell
python -m piper.download_voices en_US-lessac-medium --data-dir voices
```

The command should create both files:

- `voices/en_US-lessac-medium.onnx`
- `voices/en_US-lessac-medium.onnx.json`

The default configuration points to `voices/en_US-lessac-medium.onnx`. If you store the model elsewhere, set `TTS_MODEL_PATH` in your local `.env`. Relative paths are resolved from the backend directory.

## Verify the voice service

Start FastAPI from the backend directory:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check `GET /api/v1/voice/health`. The TTS section should report provider `piper` and `model_available: true`.

You can test speech from Swagger at `/docs` using `POST /api/v1/voice/speak`.

## Windows Smart App Control note

Piper removes Kokoro's spaCy/Misaki/preshed dependency chain, but Piper and ONNX Runtime still include native runtime components. A restrictive Windows Code Integrity policy may block those too. Do not disable Windows security to work around this. If Piper is blocked, the React app automatically falls back to the browser's built-in speech synthesis, which uses the device's installed voice and does not call a cloud TTS API.

Faster-Whisper remains the speech-to-text engine and is unchanged.
