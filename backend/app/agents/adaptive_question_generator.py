from __future__ import annotations

import json
import logging
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.ai.llm import llm
from app.agents.candidate_profile_analyzer import CandidateProfile, get_interview_strategy

logger = logging.getLogger(__name__)


class AdaptiveTechnicalQuestion(BaseModel):
    question: str = Field(min_length=10, max_length=500)
    topic: str = Field(min_length=2, max_length=100)
    resume_evidence: str = Field(min_length=2, max_length=300)
    difficulty: Literal["easy", "medium"]
    question_kind: Literal["follow_up", "new_topic"]
    evaluation_criteria: list[str] = Field(min_length=1, max_length=5)
    expected_answer_points: list[str] = Field(min_length=1, max_length=6)


_parser = PydanticOutputParser(pydantic_object=AdaptiveTechnicalQuestion)

_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a thoughtful senior interviewer conducting a live technical interview.
Generate exactly ONE next technical question, using the candidate's latest answer
and the complete conversation to decide what to ask next.

HYBRID INTERVIEW RULES:
- If the latest answer is vague, incomplete, partly incorrect, or mentions an
  interesting implementation detail that needs clarification, ask ONE focused
  follow-up about that answer. Set question_kind to follow_up.
- Otherwise move to a relevant untested skill, project detail, or practical
  concept from the resume. Set question_kind to new_topic.
- The next question must clearly depend on the resume or something the candidate
  said. Prefer their actual projects and contributions over generic trivia.
- Adapt difficulty: easy for a weak/uncertain answer; medium only when the
  candidate has demonstrated a sound understanding. Never ask advanced questions.
- Ask one concise, spoken-friendly question only. No multi-part questions.
- Never repeat or paraphrase any previous question.
- Use only technologies and facts supported by the candidate profile or interview.
- A follow-up counts as one of the 15 technical questions; do not create extra
  questions outside the fixed 15-question technical budget.
- Do not provide hints, model answers, scores, feedback, or commentary.
- Keep the question natural for a voice conversation.
- Return every required field in valid structured output.

{format_instructions}""",
        ),
        (
            "human",
            """Candidate profile:
{profile_json}

Experience-aware interview strategy:
{strategy_json}

Technical question number: {question_number} of 15

Conversation so far (ordered; includes HR and technical answers):
{history_json}

Previously asked questions (do not repeat):
{previous_questions}

Generate only the next technical question.""",
        ),
    ]
).partial(format_instructions=_parser.get_format_instructions())

_chain = _prompt | llm | _parser


async def generate_next_technical_question(
    profile: CandidateProfile,
    history: list[dict],
    question_number: int,
) -> AdaptiveTechnicalQuestion:
    """Generate one resume-grounded question based on the candidate's actual responses."""
    if not 1 <= question_number <= 15:
        raise ValueError("Technical question number must be between 1 and 15.")

    previous_questions = [item["question"] for item in history]
    latest = history[-1] if history else {}
    logger.info(
        "[ADAPTIVE_QUESTION] START technical=%d/15 after=%s",
        question_number, latest.get("question_id", "interview_start"),
    )
    result = await _chain.ainvoke(
        {
            "profile_json": profile.model_dump_json(),
            "strategy_json": json.dumps(get_interview_strategy(profile), ensure_ascii=False),
            "question_number": question_number,
            "history_json": json.dumps(history, ensure_ascii=False),
            "previous_questions": json.dumps(previous_questions, ensure_ascii=False),
        }
    )
    if result.question.strip().casefold() in {
        question.strip().casefold() for question in previous_questions
    }:
        raise ValueError("The adaptive generator repeated a previous question.")

    logger.info(
        "[ADAPTIVE_QUESTION] COMPLETE technical=%d/15 kind=%s topic=%s difficulty=%s",
        question_number, result.question_kind, result.topic, result.difficulty,
    )
    return result
