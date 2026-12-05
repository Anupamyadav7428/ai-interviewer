import hashlib
import logging
from time import perf_counter

import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agents.candidate_profile_analyzer import (
    CandidateProfile,
    analyze_candidate_profile,
    get_interview_strategy,
)
from app.agents.interview_agent import get_interview_chain_graphs
from app.agents.question_generator import generate_interview_questions
from app.ai.llm import generate_response
from app.api.v1.voice import router as voice_router
from app.core.config import settings
from app.services.gemini_live import create_ephemeral_live_token
from app.services.resume_cache import cache_profile, get_cached_profile
from app.services.interview_sessions import (
    answer_interview_question,
    start_interview_session,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)
MAX_RESUME_SIZE_BYTES = settings.MAX_RESUME_SIZE_MB * 1024 * 1024

app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered resume-based interview platform",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(voice_router, prefix="/api/v1")


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=settings.CHAT_MAX_CHARS)


class GenerateInterviewRequest(BaseModel):
    candidate_profile: CandidateProfile


class StartInterviewRequest(BaseModel):
    candidate_profile: CandidateProfile


class SubmitAnswerRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=settings.CHAT_MAX_CHARS)


@app.on_event("startup")
async def log_startup_diagnostics():
    logger.info("[STARTUP] API started")
    logger.info(
        "[STARTUP] LLM provider=%s model=%s temperature=%s reasoning=%s num_predict=%s",
        settings.LLM_PROVIDER,
        settings.LLM_MODEL,
        settings.LLM_TEMPERATURE,
        settings.LLM_REASONING,
        settings.LLM_NUM_PREDICT,
    )

    if settings.LLM_PROVIDER.lower() == "ollama":
        logger.info(
            "[STARTUP] Ollama base_url=%s",
            settings.OLLAMA_BASE_URL,
        )

    logger.info(
        "[STARTUP] Local voice configured: TTS=Kokoro voice=%s; STT=Faster-Whisper model=%s device=%s",
        settings.TTS_DEFAULT_VOICE,
        settings.STT_MODEL_SIZE,
        settings.STT_DEVICE,
    )

    try:
        graphs = get_interview_chain_graphs()
        for graph_name, ascii_graph in graphs.items():
            logger.info("[CHAIN_GRAPH:%s]\n%s", graph_name, ascii_graph)
        logger.info("[STARTUP] Printed %d ASCII LangChain graphs to backend console", len(graphs))
    except Exception:
        logger.exception("[STARTUP] Could not build LangChain graph diagnostics")


@app.get("/")
async def root():
    return {"message": "AI Interviewer API is running"}


@app.get("/api/v1/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/v1/candidates/analyze")
async def analyze_resume(file: UploadFile = File(...)):
    """Return a cached profile for an identical PDF, otherwise analyze and cache it."""
    filename = (file.filename or "").lower()
    if not filename.endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Please upload a PDF resume.")

    pdf_bytes = await file.read(MAX_RESUME_SIZE_BYTES + 1)
    if len(pdf_bytes) > MAX_RESUME_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Resume file must be {settings.MAX_RESUME_SIZE_MB} MB or smaller.",
        )
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    file_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    cached_data = get_cached_profile(file_sha256)
    if cached_data is not None:
        logger.info("[RESUME_CACHE] HIT sha256=%s", file_sha256)
        profile = CandidateProfile.model_validate(cached_data)
        return {
            "success": True,
            "candidate_profile": profile.model_dump(mode="json"),
            "interview_strategy": get_interview_strategy(profile),
            "cached": True,
            "message": "Identical resume found. Reused the previously analyzed profile.",
        }

    logger.info("[RESUME_CACHE] MISS sha256=%s; extracting and analyzing resume", file_sha256)
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            resume_text = "\n".join(page.get_text() for page in pdf)
    except Exception:
        logger.exception("Could not read uploaded resume PDF")
        raise HTTPException(status_code=422, detail="The uploaded PDF could not be read.")

    if not resume_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No selectable text found in the PDF. Scanned resumes need OCR support.",
        )

    try:
        profile = await analyze_candidate_profile(resume_text)
        profile_data = profile.model_dump(mode="json")
        cache_profile(file_sha256, profile_data)
        return {
            "success": True,
            "candidate_profile": profile_data,
            "interview_strategy": get_interview_strategy(profile),
            "cached": False,
            "message": "Resume analyzed successfully.",
        }
    except Exception:
        logger.exception("Candidate profile analysis failed")
        raise HTTPException(
            status_code=503,
            detail="Resume analysis failed. Check that the configured LLM provider and model are available.",
        )


@app.post("/api/v1/live/token")
async def create_live_token():
    """Create a short-lived, model-constrained token for the browser Live API session."""
    if not settings.GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured in backend/.env.")
    try:
        token = await create_ephemeral_live_token()
        return {"success": True, "token": token, "model": settings.GEMINI_LIVE_MODEL}
    except Exception:
        logger.exception("[GEMINI_LIVE] Could not create an ephemeral Live API token")
        raise HTTPException(status_code=502, detail="Could not create Gemini Live credentials. Verify the API key and model access in Google AI Studio.")


@app.post("/api/v1/interviews/generate")
async def generate_interview(request: GenerateInterviewRequest):
    """Generate the planned HR and technical questions without starting a session."""
    try:
        question_set = await generate_interview_questions(request.candidate_profile)
        return {
            "success": True,
            "candidate_profile": request.candidate_profile.model_dump(mode="json"),
            "interview_strategy": get_interview_strategy(request.candidate_profile),
            "interview": question_set.as_response(),
        }
    except Exception:
        logger.exception("Interview question generation failed")
        raise HTTPException(
            status_code=503,
            detail="Interview question generation failed. Check that the configured LLM provider and model are available.",
        )


@app.post("/api/v1/interviews/start")
async def start_interview(request: StartInterviewRequest):
    """Create an interview session and return its first question."""
    started = perf_counter()
    logger.info("[API] POST /interviews/start received")
    try:
        result = await start_interview_session(request.candidate_profile)
        logger.info(
            "[API] POST /interviews/start completed session_id=%s elapsed=%.2fs",
            result.get("session_id"), perf_counter() - started,
        )
        return result
    except Exception:
        logger.exception("[API] POST /interviews/start failed after %.2fs", perf_counter() - started)
        raise HTTPException(
            status_code=503,
            detail="Could not start the interview. Check that the configured LLM provider and model are available.",
        )


@app.post("/api/v1/interviews/{session_id}/answer")
async def submit_interview_answer(session_id: str, request: SubmitAnswerRequest):
    """Record the current answer; evaluate all answers only after the final question."""
    started = perf_counter()
    logger.info("[API] POST /interviews/%s/answer received", session_id)
    try:
        result = await answer_interview_question(session_id, request.answer.strip())
        logger.info(
            "[API] POST /interviews/%s/answer completed status=%s elapsed=%.2fs",
            session_id, result.get("status"), perf_counter() - started,
        )
        return result
    except KeyError:
        raise HTTPException(status_code=404, detail="Interview session not found or expired.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Could not process interview answer")
        raise HTTPException(
            status_code=503,
            detail="Could not record or finalize this interview answer. Check that the configured LLM provider and model are available.",
        )


@app.get("/api/v1/interviews/chain/graph")
async def interview_chain_graph():
    """Return ASCII diagrams for the LangChain interview pipelines."""
    return {
        "format": "ascii",
        "graphs": get_interview_chain_graphs(),
    }


@app.post("/api/v1/ai/chat")
async def chat(request: ChatRequest):
    try:
        answer = await generate_response(request.prompt.strip())
        return {"success": True, "answer": answer}
    except Exception:
        logger.exception("Local AI service request failed")
        raise HTTPException(
            status_code=503,
            detail="The AI service is unavailable. Check that the configured LLM provider and model are available.",
        )
