import pytest

from app.agents.candidate_profile_analyzer import (
    CandidateProfile,
    ExperienceBand,
    classify_experience,
    get_interview_strategy,
)


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        (0, ExperienceBand.FRESHER),
        (0.5, ExperienceBand.ZERO_TO_ONE),
        (1, ExperienceBand.ONE_TO_TWO),
        (1.9, ExperienceBand.ONE_TO_TWO),
        (2, ExperienceBand.TWO_TO_THREE),
        (2.9, ExperienceBand.TWO_TO_THREE),
        (3, ExperienceBand.THREE_TO_FIVE),
        (4.9, ExperienceBand.THREE_TO_FIVE),
        (5, ExperienceBand.FIVE_PLUS),
    ],
)
def test_classify_experience(years, expected):
    assert classify_experience(years) == expected


def test_interview_strategy_keeps_hr_and_difficulty_limits():
    profile = CandidateProfile(
        professional_experience_years=1.5,
        technical_skills=["Python", "FastAPI"],
    )

    strategy = get_interview_strategy(profile)

    assert strategy["hr_questions"] == 3
    assert strategy["technical_questions"] == 15
    assert strategy["total_questions"] == 18
    assert strategy["difficulty"] == {"minimum": "easy", "maximum": "medium"}
    assert strategy["experience_band"] == "1-2_years"
    assert strategy["ask_one_question_at_a_time"] is True


def test_internship_does_not_change_full_time_experience_band():
    profile = CandidateProfile(
        professional_experience_years=0,
        internship_experience_months=8,
    )

    assert classify_experience(profile.professional_experience_years) == ExperienceBand.FRESHER
