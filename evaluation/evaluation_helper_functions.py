import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from llama_index.core import (
    Document,
    PromptTemplate,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.prompts.default_prompts import (
    DEFAULT_TEXT_QA_PROMPT_TMPL,
)
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from openai import APIStatusError
from ragas.metrics.collections import BaseMetric

from evaluation.evaluation_config import (
    BASELINE_TOP_K,
    EVALUATION_LLM_EXTRA_ARGS,
    EVALUATION_LLM_MODEL,
    EVALUATION_METRICS,
    EVALUATION_QUESTION_LIMIT,
    EVALUATION_RESULTS_PATH,
    EXPERIMENTAL_VECTOR_STORES_PATH,
)
from evaluation.evaluation_questions import EVALUATION_DATA
from src.config import (
    DATA_PATH,
    EMBEDDING_MODEL_NAME,
    HYDE_LLM_MODEL,
    LLM_MODEL,
    LLM_SYSTEM_PROMPT,
    RERANKER_MODEL_NAME,

)
from src.provider import LLM_PROVIDER


def get_evaluation_data() -> tuple[list[str], list[str]]:
    """Returns the questions and ground truths used for the evaluation."""
    data: list[dict[str, str]] = EVALUATION_DATA[:EVALUATION_QUESTION_LIMIT]

    return (
        [item["question"] for item in data],
        [item["ground_truth"] for item in data],
    )


def get_text_qa_template() -> PromptTemplate:
    """
    Builds the answer prompt of the evaluated engine: the chatbot's
    system prompt followed by LlamaIndex's default question-answer prompt.
    """
    return PromptTemplate(
        LLM_SYSTEM_PROMPT + "\n\n" + DEFAULT_TEXT_QA_PROMPT_TMPL
    )


def get_or_build_index(
    chunk_size: int,
    chunk_overlap: int,
    embed_model: HuggingFaceEmbedding,
) -> VectorStoreIndex:
    """
    Loads the persisted vector store of this experiment if it exists.
    Otherwise builds it, persists it, and returns it.
    """
    # The embedding model is part of the name: a store built with one
    # model must never be loaded for another one.
    model_id: str = EMBEDDING_MODEL_NAME.replace("/", "_")
    vector_store_id: str = (
        f"vs_{model_id}_chunk_{chunk_size}_overlap_{chunk_overlap}"
    )
    specific_vector_store_path: Path = (
        EXPERIMENTAL_VECTOR_STORES_PATH / vector_store_id
    )

    if specific_vector_store_path.exists():
        print(f"--- Loading existing index from: {vector_store_id} ---")
        storage_context: StorageContext = StorageContext.from_defaults(
            persist_dir=str(specific_vector_store_path)
        )
        return load_index_from_storage(
            storage_context,
            embed_model=embed_model,
        )

    print(f"--- Creating new index for: {vector_store_id} ---")
    documents: list[Document] = SimpleDirectoryReader(
        input_dir=DATA_PATH
    ).load_data()

    text_splitter: SentenceSplitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    index: VectorStoreIndex = VectorStoreIndex.from_documents(
        documents,
        transformations=[text_splitter],
        embed_model=embed_model,
    )

    index.storage_context.persist(persist_dir=str(specific_vector_store_path))
    print(f"--- Saved new index to: {vector_store_id} ---")
    return index


def ask_question(
    query_engine: BaseQueryEngine,
    question: str,
    ground_truth: str,
) -> dict[str, str | list[str]]:
    """
    Asks one question and returns the four things Ragas needs to score
    it: the question, the answer, the retrieved chunks and the reference.
    """
    response_object = query_engine.query(question)

    return {
        "user_input": question,
        "response": str(response_object),
        "retrieved_contexts": [
            node.get_content() for node in response_object.source_nodes
        ],
        "reference": ground_truth,
    }


def is_rate_limit_error(error: BaseException | None) -> bool:
    """
    True if the error, or the error that caused it, is an HTTP 429 (rate
    limit) or an HTTP 402 (no credit left at OpenRouter).
    """
    while error is not None:
        if isinstance(error, APIStatusError):
            if error.status_code in (402, 429):
                return True

        # Libraries wrap the original error; follow the chain back
        error = error.__cause__ or error.__context__

    return False


def score_sample(
    sample: dict[str, str | list[str]],
    metrics: dict[str, BaseMetric],
) -> dict[str, float]:
    """
    Scores one sample with every metric. A metric that fails is recorded
    as NaN so that one bad judge answer does not stop the whole run.
    """
    scores: dict[str, float] = {}

    for name, metric in metrics.items():
        # Every metric reads only its own parts of the sample
        inputs = {field: sample[field] for field in EVALUATION_METRICS[name]}

        try:
            scores[name] = metric.score(**inputs).value
        except Exception as error:
            # A rate limit cannot be skipped: the caller has to stop
            if is_rate_limit_error(error):
                raise

            print(f"  {name} could not be scored: {str(error)[:200]}")
            scores[name] = float("nan")

    return scores


def get_checkpoint_key(
    question: str,
    ground_truth: str,
    parameters: dict[str, int | bool],
) -> str:
    """
    Identifies one scored question. The models and the system prompt are
    part of the key: a row saved with other settings is never reused.
    """
    return json.dumps(
        {
            "question": question,
            "ground_truth": ground_truth,
            "parameters": parameters,
            "provider": LLM_PROVIDER,
            "llm": LLM_MODEL,
            "helper_llm": HYDE_LLM_MODEL,
            "judge": EVALUATION_LLM_MODEL,
            "judge_args": EVALUATION_LLM_EXTRA_ARGS,
            "embedding": EMBEDDING_MODEL_NAME,
            "reranker": RERANKER_MODEL_NAME,
            "system_prompt": LLM_SYSTEM_PROMPT,
            "baseline_top_k": BASELINE_TOP_K,
        },
        sort_keys=True,
    )


def _get_checkpoint_path(filename_prefix: str) -> Path:
    """Returns the file that holds the unfinished run of one stage."""
    return EVALUATION_RESULTS_PATH / f"{filename_prefix}_checkpoint.jsonl"


def load_checkpoint(filename_prefix: str) -> dict[str, dict]:
    """Returns the rows that an interrupted run of this stage has saved."""
    checkpoint_path: Path = _get_checkpoint_path(filename_prefix)

    if not checkpoint_path.exists():
        return {}

    finished_rows: dict[str, dict] = {}

    # One JSON object per line: {"key": ..., "row": ...}
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        entry: dict = json.loads(line)
        finished_rows[entry["key"]] = entry["row"]

    print(f"--- Found {len(finished_rows)} rows from an earlier run ---")
    return finished_rows


def save_to_checkpoint(filename_prefix: str, key: str, row: dict) -> None:
    """Appends one scored row to the checkpoint file of this stage."""
    EVALUATION_RESULTS_PATH.mkdir(exist_ok=True, parents=True)

    with _get_checkpoint_path(filename_prefix).open(
        "a", encoding="utf-8"
    ) as checkpoint_file:
        checkpoint_file.write(json.dumps({"key": key, "row": row}) + "\n")


def delete_checkpoint(filename_prefix: str) -> None:
    """Removes the checkpoint file once the stage has finished."""
    _get_checkpoint_path(filename_prefix).unlink(missing_ok=True)


def save_results(
    results_df: pd.DataFrame,
    filename_prefix: str,
    parameter_names: list[str],
) -> None:
    """Saves the detailed results and a summary of averages to CSV files."""
    results_dir: Path = EVALUATION_RESULTS_PATH
    results_dir.mkdir(exist_ok=True, parents=True)
    timestamp: str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # One row per question
    detailed_path: Path = (
        results_dir / f"{filename_prefix}_detailed_{timestamp}.csv"
    )
    results_df.to_csv(detailed_path, index=False)
    print(f"--- Detailed results saved to {detailed_path} ---")

    # One row per configuration: the average of every metric.
    # A score that is NaN is left out of its average.
    summary_path: Path = (
        results_dir / f"{filename_prefix}_summary_{timestamp}.csv"
    )
    groups = results_df.groupby(parameter_names)
    avg_scores: pd.DataFrame = groups[list(EVALUATION_METRICS)].mean()
    avg_scores.insert(0, "questions", groups.size())
    avg_scores.to_csv(summary_path)
    print(f"--- Summary of average scores saved to {summary_path} ---")
