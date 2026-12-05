"""Centralized, provider-agnostic LangChain chat model factory."""

from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import settings


def create_llm() -> BaseChatModel:
    """Build the configured LangChain chat model.

    All interview agents consume the returned BaseChatModel through the same
    LCEL interface, so provider changes never leak into agent or prompt code.
    """
    provider = settings.LLM_PROVIDER.strip().lower()
    model = settings.LLM_MODEL.strip()
    if not model:
        raise ValueError("LLM_MODEL must be configured.")

    common = {"model": model, "temperature": settings.LLM_TEMPERATURE}

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=model,
            temperature=settings.LLM_TEMPERATURE,
            reasoning=settings.LLM_REASONING,
            num_predict=settings.LLM_NUM_PREDICT,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        options = {**common, "api_key": settings.OPENAI_API_KEY}
        if settings.OPENAI_BASE_URL:
            options["base_url"] = settings.OPENAI_BASE_URL
        return ChatOpenAI(**options)

    if provider in {"google", "gemini"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        # The text model may reuse the Google key already configured for Gemini Live.
        api_key = settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY is required when LLM_PROVIDER=google."
            )
        return ChatGoogleGenerativeAI(**common, google_api_key=api_key)

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        return ChatGroq(**common, api_key=settings.GROQ_API_KEY)

    raise ValueError(
        f"Unsupported LLM_PROVIDER={provider!r}. "
        "Supported providers: ollama, openai, google, groq."
    )


# Import this one shared object everywhere. Do not instantiate provider SDKs
# inside agents, services, or route handlers.
llm: BaseChatModel = create_llm()


async def generate_response(prompt: str) -> str:
    """Generate plain text using the configured chat model."""
    response = await llm.ainvoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content

    return "\n".join(
        str(block.get("text", "")) if isinstance(block, dict) else str(block)
        for block in content
    )
