from langchain_huggingface import HuggingFaceEmbeddings
import os

def get_embeddings():
    """
    Get the HuggingFaceEmbeddings instance.

    Returns:
        HuggingFaceEmbeddings: An instance of HuggingFaceEmbeddings.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=os.getenv( "EMBEDDINGS_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings