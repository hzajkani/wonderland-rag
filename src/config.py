from pathlib import Path

# --- LLM Model Configuration ---
LLM_MODEL: str = "openai/gpt-oss-120b"
# Real context window of the Groq models used here, in tokens.
# LlamaIndex assumes only 3900 tokens for Groq unless it is told.
LLM_CONTEXT_WINDOW: int = 131072
LLM_MAX_NEW_TOKENS: int = 1024
LLM_TEMPERATURE: float = 0.01
LLM_TOP_P: float = 0.95

# --- System Prompt ---
LLM_SYSTEM_PROMPT: str = (
    "You are a helpful chatbot. Be friendly and conversational."
)

# --- Chat Memory Configuration ---
CHAT_MEMORY_TOKEN_LIMIT: int = 2000

