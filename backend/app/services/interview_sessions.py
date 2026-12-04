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


async def _evaluate_completed_interview(session: InterviewSession) -> dict:
    """Evaluate every recorded response only after the final interview question."""
    started = perf_counter()
    total = len(session.history)
    logger.info(
        "[FINAL_EVALUATION] START: session_id=%s answers=%d",
        session.session_id, total,
    )

    for index, item in enumerate(session.history, start=1):
        question_started = perf_counter()
        logger.info(
            "[FINAL_EVALUATION] ANSWER %d/%d START: question_id=%s",
            index, total, item["question_id"],
        )
        evaluation = await evaluate_candidate_answer(
            profile=session.profile,
            question=item["question"],
            answer=item["answer"],
            allow_follow_up=False,
        )
        item["evaluation"] = evaluation.model_dump()
        logger.info(
            "[FINAL_EVALUATION] ANSWER %d/%d COMPLETE: question_id=%s score=%s elapsed=%.2fs",
            index, total, item["question_id"], evaluation.score,
            perf_counter() - question_started,
        )

    average_score = (
        round(sum(item["evaluation"]["score"] for item in session.history) / total, 2)
        if total else 0
    )
    logger.info(
        "[FINAL_EVALUATION] COMPLETE: session_id=%s evaluated=%d average_score=%s elapsed=%.2fs",
        session.session_id, total, average_score, perf_counter() - started,
    )
    return {
        "answered_items": total,
        "main_questions": len(session.questions),
        "average_score": average_score,
        "history": session.history,
    }


async def answer_interview_question(session_id: str, answer: str) -> dict:
    session = _get_session(session_id)
    if session.status != "in_progress":
        raise ValueError("This interview has already been completed.")
    if not answer.strip():
        raise ValueError("Answer cannot be empty.")

    answered_question = session.current_question
    session.history.append(
        {
            "question_id": answered_question["id"],
            "category": answered_question["category"],
            "question": answered_question["question"],
            "answer": answer.strip(),
            "evaluation": None,
        }
    )
    logger.info(
        "[INTERVIEW_SESSION] ANSWER RECORDED: session_id=%s question=%s answer_chars=%d; evaluation deferred until interview completion",
        session_id, answered_question.get("id"), len(answer),
    )

    session.current_index += 1
    if session.current_index >= len(session.questions):
        session.status = "evaluating"
        logger.info(
            "[INTERVIEW_SESSION] ALL QUESTIONS ANSWERED: session_id=%s; starting final evaluation",
            session_id,
        )
        summary = await _evaluate_completed_interview(session)
        session.status = "completed"
        return {
            "success": True,
            "session_id": session.session_id,
            "status": session.status,
            "progress": {
                "current": len(session.questions),
                "total": len(session.questions),
            },
            "evaluation": None,
            "current_question": None,
            "interview_summary": summary,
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
        "evaluation": None,
        "current_question": session.current_question,
        "message": "Answer recorded. Here is your next question.",
    }
