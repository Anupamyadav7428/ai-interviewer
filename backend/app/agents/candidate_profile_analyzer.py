from __future__ import annotations

from enum import Enum

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.ai.llm import llm
from app.core.config import settings


class ExperienceBand(str, Enum):
    FRESHER = "fresher"
    ZERO_TO_ONE = "0-1_year"
    ONE_TO_TWO = "1-2_years"
    TWO_TO_THREE = "2-3_years"
    THREE_TO_FIVE = "3-5_years"
    FIVE_PLUS = "5+_years"


class Education(BaseModel):
    degree: str | None = Field(default=None, description="Degree or qualification exactly as stated")
    institution: str | None = None
    graduation_year: int | None = None
    field_of_study: str | None = None


class WorkExperience(BaseModel):
    role: str | None = None
    company: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    is_internship: bool = False
    responsibilities: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)


class CandidateProject(BaseModel):
    name: str
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)
    candidate_contributions: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    full_name: str | None = None
    professional_experience_years: float = Field(
        default=0,
        ge=0,
        description="Estimated full-time professional experience; exclude internships and avoid double-counting overlapping jobs",
    )
    internship_experience_months: float = Field(default=0, ge=0)
    education: list[Education] = Field(default_factory=list)
    work_experience: list[WorkExperience] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    tools_and_frameworks: list[str] = Field(default_factory=list)
    projects: list[CandidateProject] = Field(default_factory=list)
    profile_summary: str = ""
    experience_band: ExperienceBand = ExperienceBand.FRESHER
    interview_focus: list[str] = Field(default_factory=list)


_profile_parser = PydanticOutputParser(pydantic_object=CandidateProfile)


def classify_experience(years: float) -> ExperienceBand:
    """Classify full-time experience; internships are deliberately excluded."""
    if years <= 0:
        return ExperienceBand.FRESHER
    if years < 1:
        return ExperienceBand.ZERO_TO_ONE
    if years < 2:
        return ExperienceBand.ONE_TO_TWO
    if years < 3:
        return ExperienceBand.TWO_TO_THREE
    if years < 5:
        return ExperienceBand.THREE_TO_FIVE
    return ExperienceBand.FIVE_PLUS


def get_interview_strategy(profile: CandidateProfile) -> dict:
    """Return a resume- and experience-aware plan with an easy-to-medium ceiling."""
    # Derive the band from the numeric experience value. This also handles
    # profiles created directly in code where experience_band retains its default.
    band = classify_experience(profile.professional_experience_years)

    focus_by_band = {
        ExperienceBand.FRESHER: [
            "education and computer science fundamentals",
            "resume-listed skills at beginner-to-intermediate depth",
            "academic and personal project understanding",
            "basic practical scenarios",
        ],
        ExperienceBand.ZERO_TO_ONE: [
            "fundamentals of resume-listed technologies",
            "internship and project contributions",
            "basic implementation and debugging",
            "simple practical scenarios",
        ],
        ExperienceBand.ONE_TO_TWO: [
            "hands-on use of resume-listed technologies",
            "project architecture and implementation decisions",
            "API, database and debugging fundamentals",
            "practical scenarios from day-to-day development",
        ],
        ExperienceBand.TWO_TO_THREE: [
            "framework and language fundamentals in practical depth",
            "ownership of features and project architecture",
            "database, API and performance troubleshooting",
            "medium-difficulty production scenarios",
        ],
        ExperienceBand.THREE_TO_FIVE: [
            "technical decisions and trade-offs in delivered work",
            "application architecture and integrations",
            "debugging, reliability and performance",
            "medium-difficulty real-world scenarios",
        ],
        ExperienceBand.FIVE_PLUS: [
            "technical ownership and design decisions",
            "architecture and system trade-offs at a practical level",
            "reliability, performance and mentoring examples",
            "medium-difficulty real-world scenarios",
        ],
    }

    return {
        "hr_questions": 3,
        "technical_questions": 15,
        "total_questions": 18,
        "difficulty": {"minimum": "easy", "maximum": "medium"},
        "experience_band": band.value,
        "question_focus": focus_by_band[band],
        "resume_skills": profile.technical_skills,
        "resume_projects": [project.name for project in profile.projects],
        "ask_one_question_at_a_time": True,
        "dynamic_followups": True,
    }


_profile_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an accurate, detail-oriented resume data extraction system.
Your primary task is to populate EVERY structured field from the resume, not
to write only a summary. Read the entire resume, including headings and bullet
points, before producing the profile.

Extraction rules:
- Extract the candidate's name from the resume header when present.
- Populate education with degree, institution, graduation year, and field of
  study whenever those details appear.
- Populate each employment entry with role, company, start date, end date,
  internship status, responsibilities, and technologies supported by the text.
- Populate technical_skills with programming languages and core technical
  concepts. Populate tools_and_frameworks with frameworks, libraries,
  databases, cloud platforms, DevOps tools, and developer tools.
- Populate every named project with its name, description, technologies,
  and candidate contributions from the project bullets.
- Include certifications and achievements in profile_summary or interview_focus
  when relevant; do not discard them just because there is no dedicated field.
- Do not use profile_summary as a substitute for structured fields.
- Do not leave a field empty when the resume contains evidence for it.
- Deduplicate skills, but preserve distinct technologies (for example,
  JavaScript and TypeScript are separate).
- Extract only facts supported by the resume. Never invent missing names,
  dates, degrees, employers, skills, project details, or responsibilities.
  Use null or empty lists only when the resume truly contains no evidence.

Experience rules:
- Count full-time professional experience separately from internships.
- Do not count internships, academic projects, or gaps as full-time experience.
- Avoid double-counting overlapping employment dates.
- For month/year date ranges ending in Present, estimate duration through the
  current month conservatively. If dates are unclear, do not guess.
- Set internship_experience_months separately from professional experience.

Before returning, verify that each resume section has been represented:
Professional Summary, Technical Skills, Professional Experience, Projects,
Education, and Achievements. The final structured profile must contain the
details from all sections, not merely a short summary.

{format_instructions}""",
        ),
        (
            "human",
            "Analyze this resume and return the structured candidate profile.\n\nResume:\n{resume_text}",
        ),
    ]
).partial(format_instructions=_profile_parser.get_format_instructions())


async def analyze_candidate_profile(resume_text: str) -> CandidateProfile:
    """Extract a structured profile from text extracted from an uploaded resume."""
    cleaned_text = resume_text.strip()
    if not cleaned_text:
        raise ValueError("Resume text cannot be empty.")
    if len(cleaned_text) > settings.MAX_RESUME_TEXT_CHARS:
        cleaned_text = cleaned_text[:settings.MAX_RESUME_TEXT_CHARS]

    chain = _profile_prompt | llm | _profile_parser
    profile = await chain.ainvoke({"resume_text": cleaned_text})

    # Always derive the experience band from the numeric estimate rather than
    # trusting a model-generated label.
    profile.experience_band = classify_experience(
        profile.professional_experience_years
    )
    return profile
