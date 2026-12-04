from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from time import perf_counter
from uuid import uuid4

from app.agents.candidate_profile_analyzer import CandidateProfile, get_interview_strategy
from app.agents.interview_agent import evaluate_candidate_answer
from app.agents.question_generator import generate_interview_questions
from app.core.config import settings


@dataclass
class InterviewSession:
    session_id: str
    profile: CandidateProfile
    questions: list[dict]
    current_index: int = 0
    current_question: dict = field(default_factory=dict)
    follow_up_pending: bool = False
    follow_up_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[dict] = field(default_factory=list)
    status: str = "in_progress"


logger = logging.getLogger(__name__)
_sessions: dict[str, InterviewSession] = {}


def _remove_expired_sessions() -> None:
    expiry = datetime.now(timezone.utc) - timedelta(
        minutes=settings.INTERVIEW_SESSION_TTL_MINUTES
    )
    expired = [
        session_id
        for session_id, session in _sessions.items()
        if session.created_at < expiry
    ]
    for session_id in expired:
        _sessions.pop(session_id, None)


def _get_session(session_id: str) -> InterviewSession:
    _remove_expired_sessions()
    session = _sessions.get(session_id)
    if session is None:
        raise KeyError(session_id)
    return session


async def start_interview_session(profile: CandidateProfile) -> dict:
    started = perf_counter()
    _remove_expired_sessions()
    logger.info("[INTERVIEW_SESSION] START: generating the question set")
    question_set = await generate_interview_questions(profile)
    questions = question_set.as_ordered_list()
    logger.info(
        "[INTERVIEW_SESSION] QUESTIONS READY: count=%d elapsed=%.2fs",
        len(questions), perf_counter() - started,
    )
    if not questions:
        raise ValueError("No interview questions were generated.")

    session_id = str(uuid4())
    session = InterviewSession(
        session_id=session_id,
        profile=profile,
        questions=questions,
        current_question=questions[0],
    )
    _sessions[session_id] = session
    logger.info(
        "[INTERVIEW_SESSION] CREATED: session_id=%s first_question=%s total=%d elapsed=%.2fs",
        session_id, session.current_question.get("id"), len(questions),
        perf_counter() - started,
    )

    return {
        "success": True,
        "session_id": session_id,
        "status": session.status,
        "progress": {"current": 1, "total": len(questions)},
        "interview_strategy": get_interview_strategy(profile),
        "current_question": session.current_question,
        "message": "Interview started. Answer this question to continue.",
    }


async def answer_interview_question(session_id: str, answer: str) -> dict:
    session = _get_session(session_id)
    if session.status != "in_progress":
        raise ValueError("This interview has already been completed.")
    if not answer.strip():
        raise ValueError("Answer cannot be empty.")

    answered_question = session.current_question
    evaluation_started = perf_counter()
    logger.info(
        "[INTERVIEW_SESSION] EVALUATING: session_id=%s question=%s answer_chars=%d",
        session_id, answered_question.get("id"), len(answer),
    )
    allow_follow_up = (
        session.follow_up_count < settings.INTERVIEW_MAX_FOLLOWUPS_PER_QUESTION
    )
    evaluation = await evaluate_candidate_answer(
        profile=session.profile,
        question=answered_question["question"],
        answer=answer,
        allow_follow_up=allow_follow_up,
    )

    logger.info(
        "[INTERVIEW_SESSION] EVALUATION COMPLETE: session_id=%s question=%s score=%s elapsed=%.2fs",
        session_id, answered_question.get("id"), evaluation.score,
        perf_counter() - evaluation_started,
    )
    session.history.append(
        {
            "question_id": answered_question["id"],
            "category": answered_question["category"],
            "question": answered_question["question"],
            "answer": answer,
            "evaluation": evaluation.model_dump(),
            "is_follow_up": session.follow_up_pending,
        }
    )

    if evaluation.should_follow_up and allow_follow_up:
        session.follow_up_pending = True
        session.follow_up_count += 1
        session.current_question = {
            "id": f'{answered_question["id"]}-FOLLOWUP',
            "category": answered_question["category"],
            "question": evaluation.follow_up_question,
            "purpose": "Clarify the previous answer",
        }
        return {
            "success": True,
            "session_id": session.session_id,
            "status": session.status,
            "progress": {
                "current": session.current_index + 1,
                "total": len(session.questions),
            },
            "evaluation": evaluation.model_dump(),
            "current_question": session.current_question,
            "message": "Thanks. I have one follow-up question.",
        }

    session.follow_up_pending = False
    session.follow_up_count = 0
    session.current_index += 1

    if session.current_index >= len(session.questions):
        session.status = "completed"
        return {
            "success": True,
            "session_id": session.session_id,
            "status": session.status,
            "progress": {
                "current": len(session.questions),
                "total": len(session.questions),
            },
            "evaluation": evaluation.model_dump(),
            "current_question": None,
            "interview_summary": {
                "answered_items": len(session.history),
                "main_questions": len(session.questions),
                "average_score": round(
                    sum(item["evaluation"]["score"] for item in session.history)
                    / len(session.history),
                    2,
                ),
                "history": session.history,
            },
            "message": "Interview completed. Thank you for your time.",
        }

    session.current_question = session.questions[session.current_index]
    return {
        "success": True,
        "session_id": session.session_id,
        "status": session.status,
        "progress": {
            "current": session.current_index + 1,
            "total": len(session.questions),
        },
        "evaluation": evaluation.model_dump(),
        "current_question": session.current_question,
        "message": "Answer recorded. Here is your next question.",
    }
