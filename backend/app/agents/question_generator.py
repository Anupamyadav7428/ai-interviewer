from __future__ import annotations

import json
import logging
from time import perf_counter
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator

from app.ai.llm import llm
from app.core.config import settings
from app.agents.candidate_profile_analyzer import (
    CandidateProfile,
    get_interview_strategy,
)


logger = logging.getLogger(__name__)

Difficulty = Literal["easy", "medium"]


class HRQuestion(BaseModel):
    question: str = Field(min_length=10, description="A natural question to ask the candidate")
    purpose: str = Field(min_length=3, description="What this question is intended to understand")
    evaluation_criteria: list[str] = Field(min_length=1, max_length=5)


class TechnicalQuestion(BaseModel):
    question: str = Field(min_length=10)
    topic: str = Field(min_length=2, description="The skill, concept, or project area being assessed")
    resume_evidence: str = Field(
        min_length=2,
        description="The resume skill, project, or experience that motivated this question",
    )
    difficulty: Difficulty
    evaluation_criteria: list[str] = Field(min_length=1, max_length=5)
    expected_answer_points: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Key points a satisfactory answer should cover",
    )


class InterviewQuestionSet(BaseModel):
    hr_questions: list[HRQuestion] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three HR questions: introduction, education/background, and experience or goals",
    )
    technical_questions: list[TechnicalQuestion] = Field(
        min_length=15,
        max_length=15,
        description="Exactly fifteen resume-based technical questions",
    )

    @model_validator(mode="after")
    def validate_question_set(self) -> "InterviewQuestionSet":
        all_questions = [
            item.question.strip().casefold()
            for item in [*self.hr_questions, *self.technical_questions]
        ]
        if len(all_questions) != len(set(all_questions)):
            raise ValueError("Interview questions must not contain duplicates.")
        return self

    def as_ordered_list(self) -> list[dict]:
        """Return questions in interview order with stable IDs and categories."""
        result: list[dict] = []
        for index, item in enumerate(self.hr_questions, start=1):
            result.append(
                {
                    "id": f"HR-{index}",
                    "category": "hr",
                    **item.model_dump(),
                }
            )
        for index, item in enumerate(self.technical_questions, start=1):
            result.append(
                {
                    "id": f"TECH-{index}",
                    "category": "technical",
                    **item.model_dump(),
                }
            )
        return result

    def as_response(self) -> dict:
        return {
            "total_questions": 18,
            "hr_question_count": 3,
            "technical_question_count": 15,
            "questions": self.as_ordered_list(),
        }


class FollowUpDecision(BaseModel):
    should_ask: bool
    question: str | None = Field(
        default=None,
        description="One concise follow-up question, or null when no follow-up is needed",
    )
    reason: str = Field(min_length=3)
    evaluation_criteria: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def validate_decision(self) -> "FollowUpDecision":
        if self.should_ask and not (self.question and self.question.strip()):
            raise ValueError("A follow-up question is required when should_ask is true.")
        if not self.should_ask and self.question is not None:
            raise ValueError("Question must be null when should_ask is false.")
        return self


class HRQuestionBatch(BaseModel):
    hr_questions: list[HRQuestion] = Field(min_length=3, max_length=3)


class TechnicalQuestionBatch(BaseModel):
    technical_questions: list[TechnicalQuestion] = Field(min_length=5, max_length=5)


_hr_batch_parser = PydanticOutputParser(pydantic_object=HRQuestionBatch)
_technical_batch_parser = PydanticOutputParser(pydantic_object=TechnicalQuestionBatch)
_follow_up_parser = PydanticOutputParser(pydantic_object=FollowUpDecision)


_hr_batch_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a polished, warm, professional human HR interviewer conducting a real
one-to-one video-call interview. Generate exactly 3 concise questions that sound
natural when spoken aloud, not like a questionnaire or an AI-generated script.

Use conversational phrasing such as "I'd love to hear a little about..." or
"Could you walk me through..." where it feels natural. Ask one clear thing at
a time. Avoid stiff wording, excessive formality, robotic phrases, and multi-part
questions. Do not add greetings, stage directions, labels, or commentary to the
question itself.

Cover these areas, one question each:
1. Candidate introduction and background.
2. Education or learning journey.
3. Work/internship experience, responsibilities, or career goals.
Adapt the third question to the candidate's actual profile. Distinguish internships
from full-time employment. Do not repeat questions. Return all required fields.

{format_instructions}""",
        ),
        (
            "human",
            "Candidate profile (JSON):\n{profile_json}\n\nGenerate the 3 HR questions.",
        ),
    ]
).partial(format_instructions=_hr_batch_parser.get_format_instructions())


_technical_batch_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior, approachable technical interviewer on a professional live
video call. Generate exactly 5 questions that a thoughtful human interviewer
would naturally ask aloud. Sound curious, attentive, and professional rather
than academic, scripted, or robotic.

Rules:
- Use only skills, tools, frameworks, work, and projects present in the profile.
- Adapt depth to the experience band and question_focus in the strategy.
- Every question must be easy or medium, never advanced or expert.
- Phrase questions naturally: invite the candidate to explain, walk through,
  describe, or give a practical example. Vary the openings so the interview
  feels like a real conversation.
- Ask one clear question at a time. Avoid compound questions, lecture-like
  wording, and unnecessary jargon.
- Include a mix of fundamentals, project understanding, practical usage, and
  simple day-to-day scenarios across the complete interview.
- Do not repeat or paraphrase any previously generated question.
- Do not assume technologies absent from the profile.
- Every item must include question, topic, resume_evidence, difficulty,
  evaluation_criteria, and expected_answer_points.
- Do not include answers in the question text.
Return exactly 5 complete technical questions.

{format_instructions}""",
        ),
        (
            "human",
            "Candidate profile (JSON):\n{profile_json}\n\nInterview strategy (JSON):\n{strategy_json}\n\nThis is technical batch {batch_number} of 3.\nPreviously generated questions (avoid overlap):\n{previous_questions}\n\nGenerate five new questions.",
        ),
    ]
).partial(format_instructions=_technical_batch_parser.get_format_instructions())

_follow_up_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a thoughtful human interviewer having a natural professional
conversation with a candidate. Decide whether their latest answer needs ONE
brief follow-up.

Ask a follow-up only when it would genuinely clarify an incomplete, vague,
partially incorrect, or interesting answer. Make it sound like an attentive
person responding to what they just heard, for example by briefly acknowledging
the point and asking for one specific clarification. Do not use generic praise
or repeat the original question. Do not ask a follow-up merely to prolong the
interview. Keep it relevant to the candidate's profile and current topic.
Difficulty must remain easy or medium. Ask one short, spoken-friendly question.
If the answer is sufficient, return should_ask=false and question=null.
Never introduce technologies unsupported by the profile.

{format_instructions}""",
        ),
        (
            "human",
            "Candidate profile (JSON):\n{profile_json}\n\nCurrent interview question:\n{current_question}\n\nCandidate answer:\n{candidate_answer}\n\nPreviously asked questions:\n{previous_questions}\n\nDecide whether one follow-up is useful.",
        ),
    ]
).partial(format_instructions=_follow_up_parser.get_format_instructions())


async def generate_interview_questions(
    profile: CandidateProfile,
) -> InterviewQuestionSet:
    """Generate 3 HR and 15 technical questions in small, validated LLM calls."""
    strategy = get_interview_strategy(profile)
    profile_json = profile.model_dump_json()
    strategy_json = json.dumps(strategy, ensure_ascii=False)

    # Keep each response small so local models can complete valid structured JSON.
    total_started = perf_counter()
    logger.info(
        "[QUESTION_GENERATION] START provider=%s model=%s hr_count=%s tech_count=%s batch_size=%s",
        settings.LLM_PROVIDER,
        settings.LLM_MODEL,
        settings.INTERVIEW_HR_QUESTION_COUNT,
        settings.INTERVIEW_TECH_QUESTION_COUNT,
        settings.INTERVIEW_TECH_BATCH_SIZE,
    )

    hr_chain = _hr_batch_prompt | llm | _hr_batch_parser
    stage_started = perf_counter()
    logger.info("[QUESTION_GENERATION] STAGE 1/4: generating HR questions")
    hr_batch = await hr_chain.ainvoke({"profile_json": profile_json})
    logger.info(
        "[QUESTION_GENERATION] STAGE 1/4 COMPLETE: HR questions=%d elapsed=%.2fs",
        len(hr_batch.hr_questions), perf_counter() - stage_started,
    )

    technical_chain = _technical_batch_prompt | llm | _technical_batch_parser
    technical_questions: list[TechnicalQuestion] = []
    batch_count = (
        settings.INTERVIEW_TECH_QUESTION_COUNT // settings.INTERVIEW_TECH_BATCH_SIZE
    )
    for batch_number in range(1, batch_count + 1):
        previous_questions = [question.question for question in technical_questions]
        stage_started = perf_counter()
        logger.info(
            "[QUESTION_GENERATION] STAGE %d/%d: generating technical batch %d/%d",
            batch_number + 1, batch_count + 1, batch_number, batch_count,
        )
        batch = await technical_chain.ainvoke(
            {
                "profile_json": profile_json,
                "strategy_json": strategy_json,
                "batch_number": batch_number,
                "previous_questions": json.dumps(previous_questions, ensure_ascii=False),
            }
        )
        technical_questions.extend(batch.technical_questions)
        logger.info(
            "[QUESTION_GENERATION] TECHNICAL BATCH %d/%d COMPLETE: batch_questions=%d total=%d elapsed=%.2fs",
            batch_number, batch_count, len(batch.technical_questions),
            len(technical_questions), perf_counter() - stage_started,
        )

    # Final validation still enforces exact counts and catches duplicates
    # across separate LLM calls, not just within an individual batch.
    result = InterviewQuestionSet(
        hr_questions=hr_batch.hr_questions,
        technical_questions=technical_questions,
    )
    logger.info(
        "[QUESTION_GENERATION] COMPLETE: total_questions=%d elapsed=%.2fs",
        len(result.as_ordered_list()), perf_counter() - total_started,
    )
    return result


def get_question_generation_chain_graphs() -> dict[str, str]:
    """Return ASCII visualizations for the HR, technical, and follow-up LCEL chains."""
    return {
        "hr_question_generation": (_hr_batch_prompt | llm | _hr_batch_parser).get_graph().draw_ascii(),
        "technical_question_generation": (_technical_batch_prompt | llm | _technical_batch_parser).get_graph().draw_ascii(),
        "adaptive_follow_up": (_follow_up_prompt | llm | _follow_up_parser).get_graph().draw_ascii(),
    }


async def generate_follow_up(
    profile: CandidateProfile,
    current_question: str,
    candidate_answer: str,
    previously_asked_questions: list[str] | None = None,
) -> FollowUpDecision:
    """Decide whether to ask one relevant follow-up based on the latest answer."""
    if not current_question.strip():
        raise ValueError("Current question cannot be empty.")
    if not candidate_answer.strip():
        raise ValueError("Candidate answer cannot be empty.")

    chain = _follow_up_prompt | llm | _follow_up_parser
    return await chain.ainvoke(
        {
            "profile_json": profile.model_dump_json(),
            "current_question": current_question.strip(),
            "candidate_answer": candidate_answer.strip(),
            "previous_questions": json.dumps(
                previously_asked_questions or [],
                ensure_ascii=False,
            ),
        }
    )
