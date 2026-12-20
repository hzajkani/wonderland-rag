from llama_index.core.base.llms.types import CompletionResponse
from llama_index.llms.groq import Groq

from src.model_loader import initialise_llm
from src.engine import main_chat_loop


def main() -> None:
    print("--- Main Application Starting ---")
    # Start the main chat session
    main_chat_loop()


if __name__ == "__main__":
    main()
