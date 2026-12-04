from langchain_core.vectorstores import InMemoryVectorStore

from app.ai.embeddings import get_embeddings


_embedding_function = get_embeddings()
# Temporary in-process storage. Each resume gets its own collection so one
# candidate's chunks can never be retrieved for another candidate.
_resume_stores: dict[tuple[str, str], InMemoryVectorStore] = {}


def create_vector_store(documents, user_id: str, resume_id: str):
    """Create or replace the vector store for one user's specific resume."""
    if not user_id or not resume_id:
        raise ValueError("Both user_id and resume_id are required.")

    key = (str(user_id), str(resume_id))
    store = InMemoryVectorStore(embedding=_embedding_function)
    if documents:
        store.add_documents(documents)

    _resume_stores[key] = store
    return store


def get_vector_store(user_id: str, resume_id: str) -> InMemoryVectorStore:
    """Get only the vector store belonging to the supplied user and resume."""
    if not user_id or not resume_id:
        raise ValueError("Both user_id and resume_id are required.")

    key = (str(user_id), str(resume_id))
    try:
        return _resume_stores[key]
    except KeyError as exc:
        raise ValueError("No indexed resume found for this user and resume ID.") from exc


def delete_vector_store(user_id: str, resume_id: str) -> None:
    """Remove a resume's vectors from this process's memory."""
    _resume_stores.pop((str(user_id), str(resume_id)), None)
