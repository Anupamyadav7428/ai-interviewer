
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3.5:4b",
    temperature=0.3
)


async def generate_response(prompt: str):
    response = await llm.ainvoke(prompt)
    return response.content
