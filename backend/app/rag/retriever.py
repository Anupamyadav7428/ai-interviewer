from app.core.config import settings
from app.rag.vector_store import get_vector_store


def get_retriever(user_id: str, resume_id: str):
    """Return a retriever scoped to exactly one user's resume."""
    vector_store = get_vector_store(user_id=user_id, resume_id=resume_id)
    return vector_store.as_retriever(
        search_kwargs={"k": settings.RAG_RETRIEVER_K}
    )
