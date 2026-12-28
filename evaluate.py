import sys

from evaluation.evaluation_helper_functions import is_rate_limit_error

from evaluation.evaluation_engine import (
    evaluate_baseline,
    evaluate_chunking_strategies,
    evaluate_query_rewriting,
    evaluate_reranker_strategies,

)

# Stage name on the command line -> function that runs the stage
STAGES = {
    "baseline": evaluate_baseline,
    "chunking": evaluate_chunking_strategies,
    "reranker": evaluate_reranker_strategies,
    "hyde": evaluate_query_rewriting,
}


if __name__ == "__main__":
    stage: str = sys.argv[1] if len(sys.argv) > 1 else ""

    if stage not in STAGES:
        print("Usage: python evaluate.py [" + " | ".join(STAGES) + "]")
        sys.exit(1)

    try:
        STAGES[stage]()
    except Exception as error:
        # Any other error is a real bug and should be shown in full
        if not is_rate_limit_error(error):
            raise

        print(f"\nStopped by a rate or credit limit: {error}")
        print(
            "The questions scored so far are saved. When you run the same "
            "command again, the evaluation continues where it stopped."
        )
        sys.exit(1)
