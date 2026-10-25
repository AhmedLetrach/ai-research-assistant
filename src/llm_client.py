
from openai import OpenAI

from src.config import get_api_key


def create_client() -> OpenAI:
    """Create an OpenAI-compatible client for OpenRouter."""
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=get_api_key(),
    )
