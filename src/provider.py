import os

from dotenv import load_dotenv

# Load environment variables from the .env file. "override" lets this
# file win over an old key that is still set in your terminal.
load_dotenv(override=True)

# --- API Provider ---
# Who runs the LLMs: "openrouter" (paid credit, no daily token limit)
# or "groq" (free plan, 200,000 tokens per day for every model).
# This is the only line to change when you switch.
LLM_PROVIDER: str = "openrouter"

# Both providers speak the OpenAI protocol and use the same model names.
# "extra_args" are sent along with every request.
PROVIDERS: dict[str, dict] = {
    "groq": {
        "key_name": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "extra_args": {},
    },
    "openrouter": {
        "key_name": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        # OpenRouter passes a request on to one of many hosts. Always
        # using the same host (Groq) keeps evaluation scores comparable.
        "extra_args": {
            "extra_body": {
                "provider": {"order": ["groq"], "allow_fallbacks": False}
            }
        },
    },
}

API_BASE_URL: str = PROVIDERS[LLM_PROVIDER]["base_url"]
API_EXTRA_ARGS: dict = PROVIDERS[LLM_PROVIDER]["extra_args"]


def get_api_key() -> str:
    """Reads the API key of the chosen provider from the environment."""
    key_name: str = PROVIDERS[LLM_PROVIDER]["key_name"]
    api_key: str | None = os.getenv(key_name)

    if not api_key:
        raise ValueError(
            f"{key_name} not found. Make sure it's set in your .env file."
        )

    return api_key
