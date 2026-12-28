from pathlib import Path

from src.provider import LLM_PROVIDER

# --- LLM Model Configuration (the "judge") ---
# A different model than the chatbot: it has its own rate limits and it
# does not grade its own answers.
EVALUATION_LLM_MODEL: str = "openai/gpt-oss-20b"
# Extra request arguments that are sent with every judge call.
# This model "thinks" before it answers. With the default effort it
# sometimes thinks in circles until its tokens run out; "low" stops that.
EVALUATION_LLM_EXTRA_ARGS: dict[str, str] = {"reasoning_effort": "low"}
# Upper limit for one judge answer, in tokens
EVALUATION_LLM_MAX_TOKENS: int = 4096
# Retries of one judge call after a rate-limit error (HTTP 429)
EVALUATION_LLM_MAX_RETRIES: int = 6

# --- Embedding Model Configuration (answer similarity in Ragas) ---
EVALUATION_EMBEDDING_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"

# --- Paths for Evaluation ---
EVALUATION_ROOT_PATH: Path = Path(__file__).parent
EVALUATION_RESULTS_PATH: Path = EVALUATION_ROOT_PATH / "evaluation_results/"
EXPERIMENTAL_VECTOR_STORES_PATH: Path = (
    EVALUATION_ROOT_PATH / "evaluation_vector_stores/"
)
EVALUATION_EMBEDDING_CACHE_PATH: Path = (
    EVALUATION_ROOT_PATH / "evaluation_embedding_models/"
)

# --- Ragas Evaluation Metrics ---
# Metric name -> the parts of a sample that this metric reads.
# Comment a line out to skip that metric and save judge tokens.
EVALUATION_METRICS: dict[str, tuple[str, ...]] = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_correctness": ("user_input", "response", "reference"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
}

# --- Test size ---
# How many questions to use. Keep 1 while you test the code, then
# set it to None to run all questions in evaluation_questions.py.
EVALUATION_QUESTION_LIMIT: int | None = None

# --- API Rate Limits ---
# True: pause after every question so the tokens-per-minute limit refills.
# Only the free plan of Groq needs this.
USE_RATE_LIMIT: bool = LLM_PROVIDER == "groq"
SLEEP_PER_EVALUATION: int = 60

# --- Stage 1 and 2: retrieval without a reranker ---
BASELINE_TOP_K: int = 2

# --- Stage 2: Chunking Strategy Evaluation ---
CHUNKING_STRATEGY_CONFIGS: list[dict[str, int]] = [
    {'size': 256, 'overlap': 25},
    {'size': 384, 'overlap': 40},
    {'size': 512, 'overlap': 50},
]

# --- Stage 3: Reranking Evaluation ---
RERANKER_CONFIGS: list[dict[str, int]] = [
    {'retriever_k': 10, 'reranker_n': 2},
    {'retriever_k': 10, 'reranker_n': 5},
    {'retriever_k': 20, 'reranker_n': 5},
]

# --- Stage 4: Query Rewrite Evaluation ---
# The best reranker strategy found in Stage 3.
# IMPORTANT: update this with the values that won in YOUR results.
BEST_RERANKER_STRATEGY: dict[str, int] = {
    'retriever_k': 10,
    'reranker_n': 5,
}
