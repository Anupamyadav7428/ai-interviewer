
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


SECTIONS = [
    "summary", "objective", "profile", "experience", "work experience",
    "professional experience", "education", "skills", "technical skills",
    "projects", "certifications", "achievements", "awards", "publications",
]

HEADING_RE = re.compile(
    r"^\s*(" + "|".join(
        re.escape(section) for section in sorted(SECTIONS, key=len, reverse=True)
    ) + r")\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_fallback = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=["\n\n", "\n", "• ", "- ", ". ", " "],
)


def split_resume(text: str, source: str = "resume") -> list[Document]:
    matches = list(HEADING_RE.finditer(text))
    docs: list[Document] = []

    if not matches:
        return _fallback.create_documents(
            [text],
            metadatas=[{"source": source}]
        )

    # Text before the first heading
    header = text[:matches[0].start()].strip()

    if header:
        docs.append(
            Document(
                page_content=header,
                metadata={"source": source, "section": "header"}
            )
        )

    for i, match in enumerate(matches):
        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        body = text[match.end():end].strip()
        print("Body:", body)  # Debugging line to print the body content

        if not body:
            continue

        section = match.group(1).lower()

        for chunk in _fallback.split_text(body):
            docs.append(
                Document(
                    page_content=f"{section.title()}:\n{chunk}",
                    metadata={
                        "source": source,
                        "section": section
                    }
                )
            )

    return docs
