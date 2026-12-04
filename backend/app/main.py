import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.ai.llm import generate_response
from app.core.config import settings


logger = logging.getLogger(__name__)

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


@app.get("/")
async def root():
    return {"message": "AI Interviewer API is running"}


@app.get("/api/v1/health")
async def health():
    return {"status": "healthy"}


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
