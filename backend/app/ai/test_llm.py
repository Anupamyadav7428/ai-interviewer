
from app.ai.llm import llm

print("Testing Qwen directly...")

response = llm.invoke(
    "Reply with exactly these words: QWEN IS WORKING"
)

print("\nFull response:")
print(repr(response))

print("\nResponse content:")
print(repr(response.content))

print("\nAdditional kwargs:")
print(response.additional_kwargs)

print("\nResponse metadata:")
print(response.response_metadata)
