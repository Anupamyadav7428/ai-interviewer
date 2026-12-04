from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator

from app.ai.llm import llm
from app.core.config import settings
from app.agents.candidate_profile_analyzer import CandidateProfile
from app.agents.question_generator import get_question_generation_chain_graphs


class AnswerEvaluation(BaseModel):
    score: int = Field(
        ge=settings.ANSWER_SCORE_MIN,
        le=settings.ANSWER_SCORE_MAX,
        description="Answer quality on the configured 1-to-10 scale",
    )
    feedback: str = Field(min_length=5, description="Short, constructive feedback")
    strengths: list[str] = Field(default_factory=list, max_length=4)
    improvements: list[str] = Field(default_factory=list, max_length=4)
    should_follow_up: bool = False
    follow_up_question: str | None = None

    @model_validator(mode="after")
    def validate_follow_up(self) -> "AnswerEvaluation":
        if self.should_follow_up and not (self.follow_up_question or "").strip():
            raise ValueError("A follow-up question is required when should_follow_up is true.")
        if not self.should_follow_up:
            self.follow_up_question = None
        return self


_evaluation_parser = PydanticOutputParser(pydantic_object=AnswerEvaluation)

_evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a fair, supportive technical interviewer evaluating a candidate's answer.
Evaluate only the answer to the current question, using the candidate profile as context.

Rules:
- Score from {score_min} (incorrect or missing) to {score_max} (excellent).
- Be fair to entry-level candidates. Do not expect advanced knowledge.
- Do not reward or penalize accent, grammar, answer length, or confidence.
- Consider whether the answer demonstrates the concept, practical understanding,
  and relevant experience for the candidate's experience band.
- Give concise, constructive feedback and list specific strengths/improvements.
- Ask at most one follow-up only if the answer is vague, incomplete, or contains
  a useful point that needs clarification.
- Follow-ups must stay on the same topic and remain easy or medium.
- Do not introduce technologies or facts absent from the profile.
- If allow_follow_up is false, set should_follow_up=false and follow_up_question=null.
- Never provide the ideal answer to the candidate.
- Return all required fields in valid structured output.

{format_instructions}""",
        ),
        (
            "human",
            """Candidate profile:
{profile_json}

Interview question:
{question}

Candidate answer:
{answer}

Allow a follow-up: {allow_follow_up}

Evaluate this answer.""",
        ),
    ]
).partial(
    format_instructions=_evaluation_parser.get_format_instructions(),
    score_min=settings.ANSWER_SCORE_MIN,
    score_max=settings.ANSWER_SCORE_MAX,
)

answer_evaluation_chain = _evaluation_prompt | llm | _evaluation_parser


async def evaluate_candidate_answer(
    profile: CandidateProfile,
    question: str,
    answer: str,
    allow_follow_up: bool = True,
) -> AnswerEvaluation:
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if not answer.strip():
        raise ValueError("Answer cannot be empty.")

    return await answer_evaluation_chain.ainvoke(
        {
            "profile_json": profile.model_dump_json(),
            "question": question.strip(),
            "answer": answer.strip(),
            "allow_follow_up": allow_follow_up,
        }
    )


def get_interview_chain_graphs() -> dict[str, str]:
    """Expose the real LangChain runnable graph for the answer-evaluation chain."""
    interview_flow = """flowchart TD
    A[Resume PDF] --> B[Extract resume text]
    B --> C[Analyze candidate profile]
    C --> D[Generate HR and technical questions]
    D --> E[Start interview session]
    E --> F[Ask one question]
    F --> G[Evaluate candidate answer]
    G --> H{Follow-up needed?}
    H -- Yes --> F
    H -- No --> I{More questions?}
    I -- Yes --> F
    I -- No --> J[Return interview summary]
    """
    return {
        "interview_flow": interview_flow,
        **get_question_generation_chain_graphs(),
        "answer_evaluation": answer_evaluation_chain.get_graph().draw_mermaid(),
    }
