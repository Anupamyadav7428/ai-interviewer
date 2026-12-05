from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AI Interviewer"
    APP_ENV: str = "development"
    DEBUG: bool = True
    FRONTEND_URL: str = "http://localhost:5173"

    # Gemini Live API (legacy real-time audio path; independent of local voice endpoints).
    GEMINI_API_KEY: str = ""
    GEMINI_LIVE_MODEL: str = "gemini-3.8-live"

    # Provider-agnostic LangChain chat model configuration.
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "qwen3.5:4b"
    LLM_TEMPERATURE: float = 0.3
    LLM_REASONING: bool = False
    LLM_NUM_PREDICT: int = 4096

    # Provider credentials and optional OpenAI-compatible endpoint.
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str | None = None
    GOOGLE_API_KEY: str = ""
    GROQ_API_KEY: str = ""

    # Ollama connection (used only when LLM_PROVIDER=ollama).
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Backward-compatible setting retained for older code/configurations.
    TEMPERATURE: float = 0.3

    # API limits
    MAX_RESUME_SIZE_MB: int = 10
    MAX_RESUME_TEXT_CHARS: int = 30000
    CHAT_MAX_CHARS: int = 12000

    # Local voice interview: Piper TTS and Faster-Whisper STT.
    VOICE_MAX_AUDIO_SIZE_MB: int = 15
    TTS_MODEL_PATH: str = "voices/en_US-lessac-medium.onnx"
    TTS_DEFAULT_VOICE: str = "en_US-lessac-medium"
    STT_MODEL_SIZE: str = "base"
    STT_DEVICE: str = "cpu"
    STT_COMPUTE_TYPE: str = "int8"

    # Interview policy
    INTERVIEW_HR_QUESTION_COUNT: int = 3
    INTERVIEW_TECH_QUESTION_COUNT: int = 15
    INTERVIEW_TECH_BATCH_SIZE: int = 5
    INTERVIEW_MAX_FOLLOWUPS_PER_QUESTION: int = 1
    INTERVIEW_SESSION_TTL_MINUTES: int = 180
    ANSWER_SCORE_MIN: int = 1
    ANSWER_SCORE_MAX: int = 10

    # Resume RAG
    EMBEDDINGS_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDINGS_DEVICE: str = "cpu"
    RAG_CHUNK_SIZE: int = 600
    RAG_CHUNK_OVERLAP: int = 80
    RAG_RETRIEVER_K: int = 4

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
