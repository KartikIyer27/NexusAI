
from backend.app.generation.llm_provider import generate_text


response = generate_text(
    system_instruction=(
        "You are a helpful AI assistant."
    ),
    user_prompt=(
        "Explain what Retrieval Augmented Generation "
        "is in three simple sentences."
    ),
)

print("\nGemini response:\n")
print(response)
