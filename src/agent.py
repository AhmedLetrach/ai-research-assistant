
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

from src.llm_client import create_client

from src.search import search_papers

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY is missing. Check your .env file."
    )

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

# Describe the tool the LLM is allowed to request.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": (
                "Search the local research-paper dataset by topic, "
                "title, abstract, research area, or keywords."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The research topic to search for.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of records to return.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]


def execute_tool(name: str, arguments_json: str) -> str:
    """Execute only explicitly allowed tools with validated arguments."""

    if name != "search_papers":
        return json.dumps({"error": "Unknown tool."})

    try:
        arguments = json.loads(arguments_json)

        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a JSON object.")

        if set(arguments) - {"query", "max_results"}:
            raise ValueError("Unexpected argument.")

        query = arguments.get("query")
        max_results = arguments.get("max_results", 5)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        # bool is a subclass of int in Python, so reject it explicitly.
        if type(max_results) is not int or not 1 <= max_results <= 10:
            raise ValueError("max_results must be an integer from 1 to 10.")

        results = search_papers(query, max_results=max_results)
        return json.dumps(results, ensure_ascii=False)

    except (ValueError, TypeError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)


# def ask_agent(question: str) -> str:
#     """Let the LLM request tools, execute them, and use their results."""
def ask_agent(question: str, client: OpenAI | None = None) -> str:
    """Let the LLM request tools, execute them, and use their results."""

    if not question.strip():
        raise ValueError("The question must not be empty.")

    if client is None:
        client = create_client()

    if not question.strip():
        raise ValueError("The question must not be empty.")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research assistant. "
                "Use search_papers when the user asks to find or identify "
                "papers in the local dataset. Base claims about retrieved "
                "papers only on the tool results. If no papers are found, "
                "say so. Never invent paper records or citations."
            ),
        },
        {"role": "user", "content": question},
    ]

    # Limit the number of model/tool rounds.
    for _ in range(4):
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        message = response.choices[0].message

        # If the model doesn't request a tool, return its answer.
        if not message.tool_calls:
            return message.content or "The model returned no text response."

        # Keep the assistant's tool-call message in the conversation.
        messages.append(message.model_dump(exclude_none=True))

        for tool_call in message.tool_calls:
            result = execute_tool(
                name=tool_call.function.name,
                arguments_json=tool_call.function.arguments,
            )

            # Give the tool result back to the model.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    return (
        "I stopped after four model rounds to prevent an endless tool loop. "
        "Please try a more specific question."
    )


if __name__ == "__main__":
    question = input("Ask the research assistant: ")
    print("\nAssistant:")
    print(ask_agent(question))
