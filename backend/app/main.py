import logging

import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agents.candidate_profile_analyzer import (
    CandidateProfile,
    analyze_candidate_profile,
    get_interview_strategy,
)
from app.agents.question_generator import generate_interview_questions
from app.ai.llm import generate_response
from app.core.config import settings


logger = logging.getLogger(__name__)
MAX_RESUME_SIZE_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered resume-based interview platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)


class GenerateInterviewRequest(BaseModel):
    candidate_profile: CandidateProfile


@app.get("/")
async def root():
    return {"message": "AI Interviewer API is running"}


@app.get("/api/v1/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/v1/candidates/analyze")
async def analyze_resume(file: UploadFile = File(...)):
    """Upload a PDF resume and return its structured candidate profile."""
    filename = (file.filename or "").lower()
    if not filename.endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Please upload a PDF resume.")

    pdf_bytes = await file.read(MAX_RESUME_SIZE_BYTES + 1)
    if len(pdf_bytes) > MAX_RESUME_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Resume file must be 10 MB or smaller.")
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            resume_text = "\\n".join(page.get_text() for page in pdf)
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
        strategy = get_interview_strategy(profile)
        return {
            "success": True,
            "candidate_profile": profile.model_dump(mode="json"),
            "interview_strategy": strategy,
        }
    except Exception:
        logger.exception("Candidate profile analysis failed")
        raise HTTPException(
            status_code=503,
            detail="Resume analysis failed. Check that Ollama is running and the configured model is available.",
        )


@app.post("/api/v1/interviews/generate")
async def generate_interview(request: GenerateInterviewRequest):
    """Generate the 3 HR and 15 technical questions for an analyzed profile."""
    try:
        question_set = await generate_interview_questions(request.candidate_profile)
        strategy = get_interview_strategy(request.candidate_profile)
        return {
            "success": True,
            "candidate_profile": request.candidate_profile.model_dump(mode="json"),
            "interview_strategy": strategy,
            "interview": question_set.as_response(),
        }
    except Exception:
        logger.exception("Interview question generation failed")
        raise HTTPException(
            status_code=503,
            detail="Interview question generation failed. Check that Ollama is running and the configured model supports structured output.",
        )


@app.post("/api/v1/ai/chat")
async def chat(request: ChatRequest):
    try:
        answer = await generate_response(request.prompt.strip())
        return {"success": True, "answer": answer}
    except Exception:
        logger.exception("Local AI service request failed")
        raise HTTPException(
            status_code=503,
            detail="The local AI service is unavailable. Check that Ollama is running and the configured model is installed.",
        )
