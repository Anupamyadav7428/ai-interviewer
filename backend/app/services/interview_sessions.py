from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from time import perf_counter
from uuid import uuid4

from app.agents.candidate_profile_analyzer import CandidateProfile, get_interview_strategy
from app.agents.interview_agent import evaluate_candidate_answer
from app.agents.adaptive_question_generator import generate_next_technical_question
from app.core.config import settings

logger = logging.getLogger(__name__)

HR_QUESTION_LIMIT = 3
TECHNICAL_QUESTION_LIMIT = 15
TOTAL_QUESTION_LIMIT = HR_QUESTION_LIMIT + TECHNICAL_QUESTION_LIMIT


@dataclass
class InterviewSession:
    session_id: str
    profile: CandidateProfile
    current_question: dict
    hr_answer_count: int = 0
    technical_answer_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[dict] = field(default_factory=list)
    status: str = "in_progress"


_sessions: dict[str, InterviewSession] = {}


def _remove_expired_sessions() -> None:
    expiry = datetime.now(timezone.utc) - timedelta(
        minutes=settings.INTERVIEW_SESSION_TTL_MINUTES
    )
    expired = [
        session_id for session_id, session in _sessions.items()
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


def _hr_question(profile: CandidateProfile, number: int) -> dict:
    """Create the three fixed HR prompts without waiting for an LLM call."""
    education = next(
        (item for item in profile.education if item.degree or item.field_of_study),
        None,
    )
    experience = next(
        (item for item in profile.work_experience if item.role or item.company),
        None,
    )
    project = next(iter(profile.projects), None)

    if number == 1:
        question = "To get started, could you briefly introduce yourself and tell me about your background?"
        purpose = "Understand the candidate's introduction and professional background"
    elif number == 2:
        if education:
            subject = education.degree or education.field_of_study or "education"
            institution = f" at {education.institution}" if education.institution else ""
            question = (
                f"I see you studied {subject}{institution}. "
                "How has your education or learning journey prepared you for this role?"
            )
        else:
            question = "Could you walk me through your education and the most useful things you've learned so far?"
        purpose = "Understand education and learning journey"
    else:
        if experience:
            role = experience.role or "your role"
            company = f" at {experience.company}" if experience.company else ""
            question = (
                f"I noticed your experience as {role}{company}. "
                "Could you tell me about your responsibilities and what you learned?"
            )
        elif project:
            question = (
                f"I noticed your project, {project.name}. "
                "What motivated you to build it, and what was your contribution?"
            )
        else:
            question = "What kind of role are you looking for, and what would you like to contribute in your next opportunity?"
        purpose = "Understand experience, project contribution, or career goals"

    return {
        "id": f"HR-{number}",
        "category": "hr",
        "question": question,
        "purpose": purpose,
        "evaluation_criteria": ["Clarity", "Relevance", "Specific examples"],
    }


async def start_interview_session(profile: CandidateProfile) -> dict:
    _remove_expired_sessions()
    started = perf_counter()
    session_id = str(uuid4())
    first_question = _hr_question(profile, 1)
    session = InterviewSession(
        session_id=session_id,
        profile=profile,
        current_question=first_question,
    )
    _sessions[session_id] = session
    logger.info(
        "[INTERVIEW_SESSION] CREATED: session_id=%s; first HR question ready without pre-generating 18 questions elapsed=%.3fs",
        session_id, perf_counter() - started,
    )
    return {
        "success": True,
        "session_id": session_id,
        "status": session.status,
        "progress": {"current": 1, "total": TOTAL_QUESTION_LIMIT},
        "interview_strategy": get_interview_strategy(profile),
        "current_question": session.current_question,
        "message": "Interview started. Answer the first question to continue.",
    }


async def _evaluate_completed_interview(session: InterviewSession) -> dict:
    """Evaluate all recorded responses only after the interview is finished."""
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
            "[FINAL_EVALUATION] ANSWER %d/%d COMPLETE: score=%s elapsed=%.2fs",
            index, total, evaluation.score, perf_counter() - question_started,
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
        "main_questions": HR_QUESTION_LIMIT + TECHNICAL_QUESTION_LIMIT,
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
        "[INTERVIEW_SESSION] ANSWER RECORDED: session_id=%s question=%s chars=%d",
        session_id, answered_question.get("id"), len(answer),
    )

    if answered_question["category"] == "hr":
        session.hr_answer_count += 1
    else:
        session.technical_answer_count += 1

    answered_count = len(session.history)
    if answered_count >= TOTAL_QUESTION_LIMIT:
        session.status = "evaluating"
        logger.info(
            "[INTERVIEW_SESSION] ALL QUESTIONS ANSWERED: session_id=%s; final evaluation begins",
            session_id,
        )
        try:
            summary = await _evaluate_completed_interview(session)
        except Exception:
            session.status = "evaluation_failed"
            logger.exception("[FINAL_EVALUATION] FAILED: session_id=%s", session_id)
            raise
        session.status = "completed"
        return {
            "success": True,
            "session_id": session.session_id,
            "status": session.status,
            "progress": {"current": TOTAL_QUESTION_LIMIT, "total": TOTAL_QUESTION_LIMIT},
            "evaluation": None,
            "current_question": None,
            "interview_summary": summary,
            "message": "Interview completed. Thank you for your time.",
        }

    if session.hr_answer_count < HR_QUESTION_LIMIT:
        session.current_question = _hr_question(session.profile, session.hr_answer_count + 1)
        logger.info(
            "[ADAPTIVE_QUESTION] HR question %d/%d selected from resume context",
            session.hr_answer_count + 1, HR_QUESTION_LIMIT,
        )
    else:
        next_technical_number = session.technical_answer_count + 1
        generation_started = perf_counter()
        logger.info(
            "[ADAPTIVE_QUESTION] Generating technical question %d/%d from candidate response history",
            next_technical_number, TECHNICAL_QUESTION_LIMIT,
        )
        generated = await generate_next_technical_question(
            profile=session.profile,
            history=session.history,
            question_number=next_technical_number,
        )
        session.current_question = {
            "id": f"TECH-{next_technical_number}",
            "category": "technical",
            **generated.model_dump(),
        }
        logger.info(
            "[ADAPTIVE_QUESTION] Next question ready id=%s elapsed=%.2fs",
            session.current_question["id"], perf_counter() - generation_started,
        )

    return {
        "success": True,
        "session_id": session.session_id,
        "status": session.status,
        "progress": {
            "current": min(answered_count + 1, TOTAL_QUESTION_LIMIT),
            "total": TOTAL_QUESTION_LIMIT,
        },
        "evaluation": None,
        "current_question": session.current_question,
        "message": "Answer recorded. The next question is based on your interview so far.",
    }
