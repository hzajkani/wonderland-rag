from llama_index.core.chat_engine import SimpleChatEngine
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.groq import Groq

from src.config import CHAT_MEMORY_TOKEN_LIMIT, LLM_SYSTEM_PROMPT
from src.model_loader import initialise_llm


def main_chat_loop() -> None:
    """Main chat loop for a conversational chatbot."""
    llm: Groq = initialise_llm()

    # Short-term memory: keeps only the newest messages that fit the limit
    memory: ChatMemoryBuffer = ChatMemoryBuffer.from_defaults(
        token_limit=CHAT_MEMORY_TOKEN_LIMIT
    )

    # Create a chat engine using the system prompt and the memory
    conversation: SimpleChatEngine = SimpleChatEngine.from_defaults(
        llm=llm,
        memory=memory,
        system_prompt=LLM_SYSTEM_PROMPT,
    )

    print("--- Chat Started ---")
    print("Type 'exit' or 'quit' to end the conversation.")
    print("--------------------")

    while True:
        user_input: str = input("\nYou: ").strip()

        if user_input.lower() in ["quit", "exit"]:
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        response: AgentChatResponse = conversation.chat(user_input)
        print(f"\nBot: {response}")
