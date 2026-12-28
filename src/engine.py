from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.types import (
    AgentChatResponse,
    BaseChatEngine,
)
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import BaseRetriever, TransformRetriever
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from src.config import (
    CHAT_MEMORY_TOKEN_LIMIT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_PATH,
    LLM_SYSTEM_PROMPT,
    RERANKER_MODEL_NAME,
    RERANKER_TOP_N,
    SIMILARITY_TOP_K,
    USE_HYDE,
    VECTOR_STORE_PATH,
)
from src.model_loader import (
    get_embedding_model,
    initialise_hyde_llm,
    initialise_llm,
)


def _create_new_vector_store(
    embed_model: HuggingFaceEmbedding,
) -> VectorStoreIndex:
    """Creates, saves, and returns a new vector store from documents."""
    print("Creating new vector store from all files in the 'data' folder...")

    # 1. Load: read every supported file in the data directory
    documents: list[Document] = SimpleDirectoryReader(
        input_dir=DATA_PATH
    ).load_data()

    if not documents:
        raise ValueError(
            f"No documents found in {DATA_PATH}. Cannot create vector store."
        )

    # 2. Chunk: split the documents into smaller pieces
    text_splitter: SentenceSplitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # 3. Embed: turn every chunk into a vector and index it
    index: VectorStoreIndex = VectorStoreIndex.from_documents(
        documents,
        transformations=[text_splitter],
        embed_model=embed_model,
    )

    # 4. Store: save the index to disk for future runs
    index.storage_context.persist(persist_dir=VECTOR_STORE_PATH.as_posix())
    print("Vector store created and saved.")
    return index


def get_vector_store(embed_model: HuggingFaceEmbedding) -> VectorStoreIndex:
    """Loads the vector store from disk, or creates it if it is missing."""
    # Create the parent directory if it doesn't exist
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Folder not empty -> an index was saved before -> load it
    if any(VECTOR_STORE_PATH.iterdir()):
        print("Loading existing vector store from disk...")
        storage_context: StorageContext = StorageContext.from_defaults(
            persist_dir=VECTOR_STORE_PATH.as_posix()
        )
        # The same embedding model must be used to embed the questions
        return load_index_from_storage(
            storage_context,
            embed_model=embed_model,
        )

    # Folder empty -> build the index from the documents
    return _create_new_vector_store(embed_model)


def get_chat_engine(
    llm: Groq,
    embed_model: HuggingFaceEmbedding,
) -> CondensePlusContextChatEngine:
    """Initialises and returns the conversational RAG chat engine."""
    vector_index: VectorStoreIndex = get_vector_store(embed_model)
    helper_llm: Groq = initialise_hyde_llm()

    # Stage 1 - broad retrieval: fetch SIMILARITY_TOP_K candidates
    retriever: BaseRetriever = vector_index.as_retriever(
        similarity_top_k=SIMILARITY_TOP_K
    )

    # Optional - HyDE: search with a hypothetical answer
    # ('include_original=True' also keeps the user's real question)
    if USE_HYDE:
        hyde = HyDEQueryTransform(llm=helper_llm, include_original=True)
        retriever = TransformRetriever(
            retriever=retriever,
            query_transform=hyde,
        )

    # Stage 2 - precise reranking: keep the RERANKER_TOP_N best chunks
    reranker = SentenceTransformerRerank(
        top_n=RERANKER_TOP_N,
        model=RERANKER_MODEL_NAME,
    )

    # Memory: old messages are summarised once the limit is reached
    memory = ChatSummaryMemoryBuffer.from_defaults(
        token_limit=CHAT_MEMORY_TOKEN_LIMIT,
        llm=helper_llm,
    )

    return CondensePlusContextChatEngine(
        retriever=retriever,
        llm=llm,
        memory=memory,
        system_prompt=LLM_SYSTEM_PROMPT,
        node_postprocessors=[reranker],
    )


def main_chat_loop() -> None:
    """Main application loop to run the RAG chatbot."""
    print("--- Initialising models... ---")
    llm: Groq = initialise_llm()
    embed_model: HuggingFaceEmbedding = get_embedding_model()

    chat_engine: BaseChatEngine = get_chat_engine(
        llm=llm,
        embed_model=embed_model,
    )
    print("--- RAG Chatbot Initialised. ---")
    print("Type 'exit' or 'quit' to end the conversation.")

    while True:
        try:
            user_input: str = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+D or Ctrl+C ends the chat like "exit" does
            print("\n\nBot: Goodbye!")
            break

        if user_input.lower() in ["quit", "exit"]:
            print("\nBot: Goodbye!")
            break

        # An empty message cannot be embedded, so skip it
        if not user_input:
            continue

        response: AgentChatResponse = chat_engine.chat(user_input)
        print(f"\nBot: {response}")
