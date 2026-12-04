import pytest
from pydantic import ValidationError

from app.agents.question_generator import (
    FollowUpDecision,
    HRQuestion,
    InterviewQuestionSet,
    TechnicalQuestion,
)


def make_hr_questions():
    return [
        HRQuestion(
            question="Could you introduce yourself?",
            purpose="Understand the candidate's background",
            evaluation_criteria=["Clear and structured communication"],
        ),
        HRQuestion(
            question="What did you focus on during your education?",
            purpose="Understand the candidate's learning journey",
            evaluation_criteria=["Relevant subjects and learning"],
        ),
        HRQuestion(
            question="What are you looking for in your next role?",
            purpose="Understand career goals",
            evaluation_criteria=["Role expectations"],
        ),
    ]


def make_technical_questions():
    return [
        TechnicalQuestion(
            question=f"Can you explain concept number {index} in Python?",
            topic="Python",
            resume_evidence="Python listed in candidate technical skills",
            difficulty="easy" if index % 2 else "medium",
            evaluation_criteria=["Conceptual understanding"],
            expected_answer_points=["Accurate explanation"],
        )
        for index in range(1, 16)
    ]


def test_interview_question_set_requires_exact_counts_and_orders_questions():
    question_set = InterviewQuestionSet(
        hr_questions=make_hr_questions(),
        technical_questions=make_technical_questions(),
    )

    response = question_set.as_response()

    assert response["total_questions"] == 18
    assert response["hr_question_count"] == 3
    assert response["technical_question_count"] == 15
    assert len(response["questions"]) == 18
    assert [item["id"] for item in response["questions"][:3]] == [
        "HR-1",
        "HR-2",
        "HR-3",
    ]
    assert response["questions"][3]["id"] == "TECH-1"
    assert response["questions"][-1]["id"] == "TECH-15"
    assert all(item["category"] == "hr" for item in response["questions"][:3])
    assert all(
        item["category"] == "technical"
        for item in response["questions"][3:]
    )


def test_interview_question_set_rejects_wrong_question_counts():
    with pytest.raises(ValidationError):
        InterviewQuestionSet(
            hr_questions=make_hr_questions()[:2],
            technical_questions=make_technical_questions(),
        )

    with pytest.raises(ValidationError):
        InterviewQuestionSet(
            hr_questions=make_hr_questions(),
            technical_questions=make_technical_questions()[:14],
        )


def test_interview_question_set_rejects_duplicate_questions():
    hr_questions = make_hr_questions()
    technical_questions = make_technical_questions()
    technical_questions[0].question = hr_questions[0].question

    with pytest.raises(ValidationError, match="must not contain duplicates"):
        InterviewQuestionSet(
            hr_questions=hr_questions,
            technical_questions=technical_questions,
        )


def test_technical_question_only_allows_easy_or_medium_difficulty():
    with pytest.raises(ValidationError):
        TechnicalQuestion(
            question="Explain Python decorators with an example.",
            topic="Python",
            resume_evidence="Python listed in resume",
            difficulty="hard",
            evaluation_criteria=["Correct explanation"],
            expected_answer_points=["Definition"],
        )


def test_follow_up_decision_requires_question_when_enabled():
    with pytest.raises(ValidationError):
        FollowUpDecision(
            should_ask=True,
            question=None,
            reason="The answer needs clarification",
        )


def test_follow_up_decision_has_no_question_when_disabled():
    decision = FollowUpDecision(
        should_ask=False,
        question=None,
        reason="The candidate gave a complete answer",
    )

    assert decision.should_ask is False
    assert decision.question is None


def test_follow_up_decision_rejects_question_when_disabled():
    with pytest.raises(ValidationError):
        FollowUpDecision(
            should_ask=False,
            question="Can you explain that further?",
            reason="No follow-up is needed",
        )
