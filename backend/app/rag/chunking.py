import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


SECTIONS = [
    "summary", "objective", "profile", "experience", "work experience",
    "professional experience", "education", "skills", "technical skills",
    "projects", "certifications", "achievements", "awards", "publications",
]

HEADING_RE = re.compile(
    r"^\\s*(" + "|".join(
        re.escape(section) for section in sorted(SECTIONS, key=len, reverse=True)
    ) + r")\\s*:?\\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_fallback = RecursiveCharacterTextSplitter(
    chunk_size=settings.RAG_CHUNK_SIZE,
    chunk_overlap=settings.RAG_CHUNK_OVERLAP,
    separators=["\\n\\n", "\\n", "• ", "- ", ". ", " "],
)


def split_resume(text: str, source: str = "resume") -> list[Document]:
    """Split resume text by recognized section headings, then by configured size."""
    if not text or not text.strip():
        return []

    matches = list(HEADING_RE.finditer(text))
    docs: list[Document] = []

    if not matches:
        return _fallback.create_documents(
            [text.strip()],
            metadatas=[{"source": source, "section": "general"}],
        )

    header = text[:matches[0].start()].strip()
    if header:
        for chunk in _fallback.split_text(header):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"source": source, "section": "header"},
                )
            )

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if not body:
            continue

        section = match.group(1).lower()
        for chunk in _fallback.split_text(body):
            docs.append(
                Document(
                    page_content=f"{section.title()}:\\n{chunk}",
                    metadata={"source": source, "section": section},
                )
            )

    return docs
