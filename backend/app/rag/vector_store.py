
from langchain_core.vectorstores import InMemoryVectorStore
from app.ai.embeddings import get_embeddings

# Initialize embedding model
embedding_function = get_embeddings()

# Initialize in-memory vector store
vector_store = InMemoryVectorStore(
    embedding=embedding_function
)


def create_vector_store(documents, user_id=None, resume_id=None):
    vector_store.add_documents(documents)
    return vector_store
