
from app.rag.document_loader import load_resume
from app.rag.chunking import split_resume
from app.rag.vector_store import create_vector_store
from app.rag.retriever import get_retriever
from app.rag.prompts import rag_chain

print("1. Loading resume...")
documents = load_resume("../Anupam_22131310016 (21).pdf")

print("2. Splitting resume...")
resume_text = "\n".join(
    document.page_content for document in documents
)

chunks = split_resume(resume_text)
print(f"Created {len(chunks)} chunks")

print("3. Creating vector store...")
create_vector_store(
    chunks,
)

print("4. Retrieving relevant context...")
retriever = get_retriever()

question = "could you tell me about the candidate's technical skills and experience?"
results = retriever.invoke(question)

context = "\n\n".join(
    doc.page_content for doc in results
)

print(f"Retrieved {len(results)} relevant chunks")

print("\nRetrieved Context:")
print(context)

print("\n5. Sending context to Qwen...")
response = rag_chain.invoke({
    "context": context,
    "question": question
})

print("\n6. AI RESPONSE:")
print(response.content if hasattr(response, "content") else response)
print("\nRAG pipeline completed successfully!")
