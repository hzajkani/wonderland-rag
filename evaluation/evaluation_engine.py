import time

import pandas as pd
from llama_index.core.indices import VectorStoreIndex
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import (
    BaseQueryEngine,
    RetrieverQueryEngine,
    TransformQueryEngine,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from ragas.metrics.collections import BaseMetric

from evaluation.evaluation_config import (
    BASELINE_TOP_K,
    BEST_RERANKER_STRATEGY,
    CHUNKING_STRATEGY_CONFIGS,
    RERANKER_CONFIGS,
    SLEEP_PER_EVALUATION,
    USE_RATE_LIMIT,
)
from evaluation.evaluation_helper_functions import (
    ask_question,
    delete_checkpoint,
    get_checkpoint_key,
    get_evaluation_data,
    get_or_build_index,
    get_text_qa_template,
    load_checkpoint,
    save_results,
    save_to_checkpoint,
    score_sample,
)
from evaluation.evaluation_model_loader import JUDGE_USAGE, load_ragas_metrics
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, RERANKER_MODEL_NAME
from src.model_loader import (
    get_embedding_model,
    initialise_hyde_llm,
    initialise_llm,
)

# One experiment: the engine to test and the parameters that describe it
Experiment = tuple[BaseQueryEngine, dict[str, int | bool]]


def _run_experiments(
    filename_prefix: str,
    experiments: list[Experiment],
) -> None:
    """
    Asks every question to every engine, scores the answers with Ragas
    and saves the results. Every scored question is also written to a
    checkpoint file, so an interrupted run continues where it stopped.
    """
    metrics: dict[str, BaseMetric] = load_ragas_metrics()
    questions, ground_truths = get_evaluation_data()
    finished_rows: dict[str, dict] = load_checkpoint(filename_prefix)

    # One job = one question for one engine
    jobs = [
        (query_engine, parameters, question, ground_truth)
        for query_engine, parameters in experiments
        for question, ground_truth in zip(
            questions, ground_truths, strict=True
        )
    ]
    rows: list[dict] = []

    for job_number, job in enumerate(jobs, start=1):
        query_engine, parameters, question, ground_truth = job
        print(f"[{job_number}/{len(jobs)}] {parameters} '{question[:40]}...'")

        key: str = get_checkpoint_key(question, ground_truth, parameters)

        if key in finished_rows:
            print("  Scored in an earlier run, skipping.")
            rows.append(finished_rows[key])
            continue

        tokens_before: int = JUDGE_USAGE["tokens"]

        # The system under test answers, then the judge scores the answer
        sample = ask_question(query_engine, question, ground_truth)
        scores: dict[str, float] = score_sample(sample, metrics)

        # The parameters become columns to help tracking
        row: dict = {**sample, **scores, **parameters}
        save_to_checkpoint(filename_prefix, key, row)
        rows.append(row)

        print("  " + ", ".join(f"{n}={s:.2f}" for n, s in scores.items()))
        print(f"  Judge tokens: {JUDGE_USAGE['tokens'] - tokens_before}")

        # Pause to respect API rate limits, but not after the last job
        if USE_RATE_LIMIT and job_number < len(jobs):
            print(f"Taking a {SLEEP_PER_EVALUATION} second breather...")
            time.sleep(SLEEP_PER_EVALUATION)

    save_results(
        pd.DataFrame(rows),
        filename_prefix,
        parameter_names=list(experiments[0][1]),
    )
    delete_checkpoint(filename_prefix)
    print(
        f"--- Judge total: {JUDGE_USAGE['calls']} calls, "
        f"{JUDGE_USAGE['tokens']} tokens ---"
    )


def _build_reranked_engine(
    index: VectorStoreIndex,
    llm: Groq,
    retriever_k: int,
    reranker_n: int,
) -> RetrieverQueryEngine:
    """Builds the two-stage engine: broad retrieval, then reranking."""
    retriever = index.as_retriever(similarity_top_k=retriever_k)

    reranker = SentenceTransformerRerank(
        top_n=reranker_n,
        model=RERANKER_MODEL_NAME,
    )

    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=[reranker],
        llm=llm,
        text_qa_template=get_text_qa_template(),
    )


def evaluate_baseline() -> None:
    """Stage 1: evaluates the RAG system with the settings from config.py."""
    print("--- Stage 1: Evaluating Baseline Configuration ---")

    llm_to_test: Groq = initialise_llm()
    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    query_engine: BaseQueryEngine = index.as_query_engine(
        similarity_top_k=BASELINE_TOP_K,
        llm=llm_to_test,
        text_qa_template=get_text_qa_template(),
    )

    experiments: list[Experiment] = [
        (
            query_engine,
            {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP},
        )
    ]

    _run_experiments("baseline_evaluation", experiments)
    print("--- Baseline Evaluation Complete ---")


def evaluate_chunking_strategies() -> None:
    """Stage 2: evaluates different chunk sizes and overlaps."""
    print("--- Stage 2: Evaluating Chunking Strategies ---")

    llm_to_test: Groq = initialise_llm()
    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    experiments: list[Experiment] = []

    for config in CHUNKING_STRATEGY_CONFIGS:
        chunk_size, chunk_overlap = config["size"], config["overlap"]

        # Every configuration gets its own vector store
        index: VectorStoreIndex = get_or_build_index(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_model=embed_model_to_test,
        )

        query_engine: BaseQueryEngine = index.as_query_engine(
            similarity_top_k=BASELINE_TOP_K,
            llm=llm_to_test,
            text_qa_template=get_text_qa_template(),
        )

        experiments.append(
            (
                query_engine,
                {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
            )
        )

    _run_experiments("chunking_evaluation", experiments)
    print("--- Chunking Strategy Evaluation Complete ---")


def evaluate_reranker_strategies() -> None:
    """Stage 3: evaluates reranker settings on the best chunking."""
    print("--- Stage 3: Evaluating Reranker Strategies ---")

    llm_to_test: Groq = initialise_llm()
    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    # CHUNK_SIZE and CHUNK_OVERLAP hold the winner of Stage 2
    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    experiments: list[Experiment] = []

    for config in RERANKER_CONFIGS:
        retriever_k, reranker_n = config["retriever_k"], config["reranker_n"]

        query_engine: BaseQueryEngine = _build_reranked_engine(
            index, llm_to_test, retriever_k, reranker_n
        )

        experiments.append(
            (
                query_engine,
                {
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "retriever_k": retriever_k,
                    "reranker_n": reranker_n,
                },
            )
        )

    _run_experiments("reranker_evaluation", experiments)
    print("--- Reranker Strategy Evaluation Complete ---")


def evaluate_query_rewriting() -> None:
    """Stage 4: evaluates HyDE on top of the best reranker strategy."""
    print("--- Stage 4: Evaluating Query Rewriting (HyDE) ---")

    llm_to_test: Groq = initialise_llm()
    hyde_llm: Groq = initialise_hyde_llm()
    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    best_retriever_k: int = BEST_RERANKER_STRATEGY["retriever_k"]
    best_reranker_n: int = BEST_RERANKER_STRATEGY["reranker_n"]

    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    experiments: list[Experiment] = []

    # Same pipeline twice: without and with HyDE
    for use_hyde in [False, True]:
        query_engine: BaseQueryEngine = _build_reranked_engine(
            index, llm_to_test, best_retriever_k, best_reranker_n
        )

        if use_hyde:
            hyde_transform = HyDEQueryTransform(
                llm=hyde_llm,
                include_original=True,
            )
            query_engine = TransformQueryEngine(
                query_engine,
                query_transform=hyde_transform,
            )

        experiments.append(
            (
                query_engine,
                {
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "retriever_k": best_retriever_k,
                    "reranker_n": best_reranker_n,
                    "use_hyde": use_hyde,
                },
            )
        )

    _run_experiments("query_rewrite_evaluation", experiments)
    print("--- Query Rewrite Evaluation Complete ---")
