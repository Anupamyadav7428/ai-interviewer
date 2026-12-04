from langchain_ollama import ChatOllama

from app.core.config import settings


llm = ChatOllama(
    base_url=settings.OLLAMA_BASE_URL,
    model=settings.OLLAMA_MODEL,
    temperature=settings.LLM_TEMPERATURE,
    # Qwen3.5 can spend the generation budget reasoning instead of returning JSON.
    reasoning=settings.LLM_REASONING,
    num_predict=settings.LLM_NUM_PREDICT,
)


async def generate_response(prompt: str) -> str:
    """Generate a response using the configured local Ollama model."""
    response = await llm.ainvoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content

    return "\n".join(
        str(block.get("text", "")) if isinstance(block, dict) else str(block)
        for block in content
    )
