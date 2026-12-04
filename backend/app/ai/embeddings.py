from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings


def get_embeddings() -> HuggingFaceEmbeddings:
    """Create the configured local sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDINGS_MODEL_NAME,
        model_kwargs={"device": settings.EMBEDDINGS_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
