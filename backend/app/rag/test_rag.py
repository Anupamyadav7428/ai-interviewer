import argparse
from pathlib import Path

from app.rag.chunking import split_resume
from app.rag.document_loader import load_resume
from app.rag.prompts import rag_chain
from app.rag.retriever import get_retriever
from app.rag.vector_store import create_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local resume RAG smoke test.")
    parser.add_argument("pdf_path", type=Path, help="Path to the resume PDF")
    args = parser.parse_args()

    if not args.pdf_path.is_file():
        parser.error(f"Resume PDF does not exist: {args.pdf_path}")

    print("1. Loading resume...")
    documents = load_resume(str(args.pdf_path))

    print("2. Splitting resume...")
    resume_text = "\n".join(document.page_content for document in documents)
    chunks = split_resume(resume_text, source=args.pdf_path.name)
    if not chunks:
        raise RuntimeError("No readable text was extracted from the resume PDF.")

    print(f"Created {len(chunks)} chunks")

    user_id = "local-smoke-test-user"
    resume_id = args.pdf_path.stem

    print("3. Creating vector store...")
    create_vector_store(chunks, user_id=user_id, resume_id=resume_id)

    print("4. Retrieving relevant context...")
    retriever = get_retriever(user_id=user_id, resume_id=resume_id)
    question = "What are the candidate's technical skills and experience?"
    results = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in results)

    print(f"Retrieved {len(results)} relevant chunks")
    print("\n5. Sending context to Qwen...")
    response = rag_chain.invoke({"context": context, "question": question})

    print("\n6. AI RESPONSE:")
    print(response.content if hasattr(response, "content") else response)
    print("\nRAG pipeline completed successfully!")


if __name__ == "__main__":
    main()
