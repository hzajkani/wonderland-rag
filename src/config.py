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
    "You are a helpful assistant that answers questions about the "
    "provided documents. Use only the retrieved context. If the answer "
    "is not in the context, say that you don't know."
)

# --- Embedding Model Configuration ---
# This model reads at most 512 tokens. The text splitter counts tokens
# with a different tokenizer, so keep CHUNK_SIZE clearly below that limit.
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"

# --- RAG/VectorStore Configuration ---
# Number of chunks fetched from the vector store (before reranking)
SIMILARITY_TOP_K: int = 10
# The size of each text chunk in tokens
CHUNK_SIZE: int = 256
# The overlap between adjacent text chunks in tokens
CHUNK_OVERLAP: int = 25

# --- Chat Memory Configuration ---
CHAT_MEMORY_TOKEN_LIMIT: int = 2000

# --- Reranker Configuration ---
RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Number of chunks passed to the LLM after reranking
RERANKER_TOP_N: int = 5

# --- Query Rewriting ---
# Switch on only if your Stage 4 evaluation shows that HyDE helps.
USE_HYDE: bool = True

# --- Persistent Storage Paths (pathlib handles Windows/macOS/Linux) ---
ROOT_PATH: Path = Path(__file__).parent.parent
DATA_PATH: Path = ROOT_PATH / "data/"
EMBEDDING_CACHE_PATH: Path = ROOT_PATH / "local_storage/embedding_model/"
VECTOR_STORE_PATH: Path = ROOT_PATH / "local_storage/vector_store/"

# --- Helper LLM (HyDE passages and chat summaries) ---
HYDE_LLM_MODEL: str = "openai/gpt-oss-20b"
