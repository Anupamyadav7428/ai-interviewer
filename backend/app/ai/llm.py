from langchain_ollama import ChatOllama

from app.core.config import settings


llm = ChatOllama(
    base_url=settings.OLLAMA_BASE_URL,
    model=settings.OLLAMA_MODEL,
    temperature=0.3,
    # Qwen3.5 may spend the entire generation budget reasoning and return
    # empty message.content. Disable reasoning for deterministic JSON tasks.
    reasoning=False,
    # Leave enough room for the complete Pydantic JSON response.
    num_predict=4096,
)


async def generate_response(prompt: str) -> str:
    """Generate a response using the configured local Ollama model."""
    response = await llm.ainvoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content

    # LangChain may return a list of content blocks for some model adapters.
    return "\n".join(
        str(block.get("text", "")) if isinstance(block, dict) else str(block)
        for block in content
    )
