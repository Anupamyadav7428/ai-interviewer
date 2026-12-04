from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.ai.llm import generate_response


app = FastAPI(
    title="AI Interviewer API",
    description="AI-powered resume-based interview platform",
    version="1.0.0"
)


class ChatRequest(BaseModel):
    prompt: str


@app.get("/")
async def root():
    return {
        "message": "AI Interviewer API is running"
    }


@app.get("/api/v1/health")
async def health():
    return {
        "status": "healthy"
    }


@app.post("/api/v1/ai/chat")
async def chat(request: ChatRequest):

    try:
        answer = await generate_response(request.prompt)

        return {
            "success": True,
            "answer": answer
        }

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Local AI service unavailable: {str(error)}"
        )