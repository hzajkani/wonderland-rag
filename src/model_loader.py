from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from src.config import (
    EMBEDDING_CACHE_PATH,
    EMBEDDING_MODEL_NAME,
    HYDE_LLM_MODEL,
    LLM_CONTEXT_WINDOW,
    LLM_MODEL,
)
from src.provider import API_BASE_URL, API_EXTRA_ARGS, get_api_key


def initialise_llm() -> Groq:
    """Initialises the main LLM that answers the questions."""
    return Groq(
        api_key=get_api_key(),
        api_base=API_BASE_URL,
        additional_kwargs=API_EXTRA_ARGS,
        model=LLM_MODEL,
        context_window=LLM_CONTEXT_WINDOW,
    )


def initialise_hyde_llm() -> Groq:
    """Initialises a smaller, faster LLM for helper calls."""
    return Groq(
        api_key=get_api_key(),
        api_base=API_BASE_URL,
        additional_kwargs=API_EXTRA_ARGS,
        model=HYDE_LLM_MODEL,
        context_window=LLM_CONTEXT_WINDOW,
    )


def get_embedding_model() -> HuggingFaceEmbedding:
    """Initialises and returns the HuggingFace embedding model."""
    # Create the cache directory if it doesn't exist
    EMBEDDING_CACHE_PATH.mkdir(parents=True, exist_ok=True)

    return HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        cache_folder=EMBEDDING_CACHE_PATH.as_posix(),
    )
