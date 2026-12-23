import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletion
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.llms.base import InstructorLLM
from ragas.metrics.collections import (
    AnswerCorrectness,
    BaseMetric,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from evaluation.evaluation_config import (
    EVALUATION_EMBEDDING_CACHE_PATH,
    EVALUATION_EMBEDDING_MODEL_NAME,
    EVALUATION_LLM_EXTRA_ARGS,
    EVALUATION_LLM_MAX_RETRIES,
    EVALUATION_LLM_MAX_TOKENS,
    EVALUATION_LLM_MODEL,
    EVALUATION_METRICS,
    GROQ_API_BASE_URL,
)

# Load environment variables from the .env file
load_dotenv()

# Running total of what the judge has cost in this run
JUDGE_USAGE: dict[str, int] = {"calls": 0, "tokens": 0}


def _count_judge_tokens(response: ChatCompletion) -> None:
    """Adds the tokens of one judge answer to the running total."""
    JUDGE_USAGE["calls"] += 1

    if response.usage is not None:
        JUDGE_USAGE["tokens"] += response.usage.total_tokens


def initialise_evaluation_llm() -> InstructorLLM:
    """Initialises the Groq LLM that judges the answers."""
    api_key: str | None = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Make sure it's set in your .env file."
        )

    # Groq speaks the OpenAI protocol, so the OpenAI client can call it.
    # After a rate-limit error the client waits and retries by itself.
    client = OpenAI(
        api_key=api_key,
        base_url=GROQ_API_BASE_URL,
        max_retries=EVALUATION_LLM_MAX_RETRIES,
    )

    # Ragas wraps the client so that every judge answer is checked
    # against a schema (structured output)
    ragas_llm: InstructorLLM = llm_factory(
        EVALUATION_LLM_MODEL,
        provider="groq",
        client=client,
        max_tokens=EVALUATION_LLM_MAX_TOKENS,
        **EVALUATION_LLM_EXTRA_ARGS,
    )

    # Call _count_judge_tokens after every answer of the judge
    ragas_llm.client.on("completion:response", _count_judge_tokens)

    return ragas_llm


def load_ragas_metrics() -> dict[str, BaseMetric]:
    """Builds the four Ragas metrics with their judge LLM and embeddings."""
    print("--- Loading Ragas LLM and Embeddings ---")

    ragas_llm: InstructorLLM = initialise_evaluation_llm()

    # The embedding model Ragas uses for answer similarity
    EVALUATION_EMBEDDING_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    ragas_embeddings = HuggingFaceEmbeddings(
        model=EVALUATION_EMBEDDING_MODEL_NAME,
        cache_folder=EVALUATION_EMBEDDING_CACHE_PATH.as_posix(),
    )

    all_metrics: dict[str, BaseMetric] = {
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_correctness": AnswerCorrectness(
            llm=ragas_llm,
            embeddings=ragas_embeddings,
        ),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall": ContextRecall(llm=ragas_llm),
    }

    # Only the metrics that are switched on in the config
    return {name: all_metrics[name] for name in EVALUATION_METRICS}


