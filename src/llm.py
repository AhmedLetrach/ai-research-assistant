
import os

from dotenv import load_dotenv
from openai import OpenAI


# Load configuration from the project's .env file.
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY is missing. Check your .env file."
    )


# Create a client that sends requests to OpenRouter.
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)


def ask_llm(question: str) -> str:
    """Send a question to the model and return its text response."""
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research assistant. "
                    "Be clear and do not invent scientific references."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("The model returned no text response.")

    return answer


if __name__ == "__main__":
    question = input("Ask the research assistant: ")
    print("\nAssistant:")
    print(ask_llm(question))
