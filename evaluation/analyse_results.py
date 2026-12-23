import sys
from pathlib import Path

import pandas as pd

RESULTS_PATH: Path = Path(__file__).parent / "evaluation_results"
METRICS: list[str] = [
    "faithfulness",
    "answer_correctness",
    "context_precision",
    "context_recall",
]

if __name__ == "__main__":
    # e.g. baseline_evaluation, chunking_evaluation, reranker_evaluation
    prefix: str = sys.argv[1] if len(sys.argv) > 1 else "baseline_evaluation"

    summary_files = sorted(RESULTS_PATH.glob(f"{prefix}_summary_*.csv"))
    if not summary_files:
        print(f"No summary file found for '{prefix}' in {RESULTS_PATH}")
        sys.exit(1)

    # The newest file is the last one (the timestamp is in the name)
    summary: pd.DataFrame = pd.read_csv(summary_files[-1])

    # A metric that was switched off in the config has no column
    scored_metrics: list[str] = [m for m in METRICS if m in summary.columns]
    summary["mean_score"] = summary[scored_metrics].mean(axis=1)

    print(f"--- {summary_files[-1].name} ---")
    print(summary.round(3).to_string(index=False))
