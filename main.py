from llama_index.core.base.llms.types import CompletionResponse
from llama_index.llms.groq import Groq

from src.model_loader import initialise_llm


def main() -> None:
    print("--- Main Application Starting ---")
    llm: Groq = initialise_llm()

    # One single request: no memory, no documents yet
    response: CompletionResponse = llm.complete(
        "Explain in two sentences what a Large Language Model is."
    )
    print(response.text)


if __name__ == "__main__":
    main()
