from __future__ import annotations

import json
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator

from app.ai.llm import llm
from app.agents.candidate_profile_analyzer import (
    CandidateProfile,
    get_interview_strategy,
)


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


_question_parser = PydanticOutputParser(pydantic_object=InterviewQuestionSet)
_follow_up_parser = PydanticOutputParser(pydantic_object=FollowUpDecision)


_question_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an experienced but fair technical interviewer.
Create a personalized interview plan using only the supplied candidate profile.

The interview MUST contain exactly 3 HR questions and exactly 15 technical
questions. The three HR questions must cover:
1. Candidate introduction and background.
2. Education or learning journey.
3. Work/internship experience, responsibilities, or career goals. Adapt this
   to the candidate; do not imply internships are full-time employment.

Technical question rules:
- Base questions on skills, tools, frameworks, work, and projects in the profile.
- Prioritize the candidate's strongest/repeated resume skills and concrete project work.
- Include a sensible mix of fundamentals, project understanding, practical usage,
  and simple day-to-day scenarios.
- Adapt depth to the experience band and question_focus in the strategy.
- Keep every question easy or medium. Never create advanced, expert, or trivia questions.
- Do not assume a skill or technology that is absent from the profile. If the
  profile has few technical details, use broadly relevant computer science
  fundamentals and clearly identify that basis in resume_evidence.
- Ask clear, conversational questions, one concept at a time.
- Do not repeat or paraphrase the same question.
- For each technical question, include a topic, resume_evidence, difficulty,
  evaluation_criteria, and expected_answer_points.
- Do not include answers in the question text.
Return exactly the requested counts; do not add or remove questions.

{format_instructions}""",
        ),
        (
            "human",
            "Candidate profile (JSON):\n{profile_json}\n\nInterview strategy (JSON):\n{strategy_json}\n\nGenerate the complete interview question set.",
        ),
    ]
).partial(format_instructions=_question_parser.get_format_instructions())

_follow_up_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are conducting a supportive, adaptive technical interview.
Decide whether the candidate's latest answer needs ONE follow-up question.

Ask a follow-up only when it will clarify an incomplete, vague, partially
incorrect, or interesting answer. Do not ask one merely to prolong the interview.
Do not repeat the original question or any previously asked question.
Keep the follow-up relevant to the candidate's profile and current topic.
Difficulty must remain easy or medium. Ask only one short, conversational
question. If the answer is already sufficient, return should_ask=false and
question=null. Never introduce technologies not supported by the profile.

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
    """Generate exactly 3 HR and 15 resume-aware technical questions."""
    strategy = get_interview_strategy(profile)
    chain = _question_prompt | llm | _question_parser
    return await chain.ainvoke(
        {
            "profile_json": profile.model_dump_json(),
            "strategy_json": json.dumps(strategy, ensure_ascii=False),
        }
    )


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
