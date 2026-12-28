import math

import httpx
import pandas as pd
import pytest
from openai import APIStatusError

from evaluation import evaluation_helper_functions as helpers


class FakeMetric:
    """Stands in for a Ragas metric, so that no judge LLM is called."""

    def __init__(self, result: float | Exception) -> None:
        self.result = result

    def score(self, **inputs):
        if isinstance(self.result, Exception):
            raise self.result
        return type("Result", (), {"value": self.result})()


def make_api_error(status_code: int) -> APIStatusError:
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(status_code, request=request)
    return APIStatusError("error", response=response, body=None)


@pytest.fixture
def results_path(tmp_path, monkeypatch):
    """Sends all result files to a temporary folder."""
    monkeypatch.setattr(helpers, "EVALUATION_RESULTS_PATH", tmp_path)
    return tmp_path


SAMPLE = {
    "user_input": "question",
    "response": "answer",
    "retrieved_contexts": ["chunk"],
    "reference": "reference",
}


@pytest.mark.parametrize(
    ("status_code", "expected"), [(429, True), (402, True), (500, False)]
)
def test_rate_limit_detection(status_code: int, expected: bool) -> None:
    error = make_api_error(status_code)

    assert helpers.is_rate_limit_error(error) is expected


def test_rate_limit_is_found_behind_a_wrapping_error() -> None:
    wrapper = RuntimeError("wrapped")
    wrapper.__cause__ = make_api_error(429)

    assert helpers.is_rate_limit_error(wrapper)


def test_failed_metric_becomes_nan() -> None:
    metrics = {
        "faithfulness": FakeMetric(0.5),
        "context_recall": FakeMetric(ValueError("bad judge answer")),
    }

    scores = helpers.score_sample(SAMPLE, metrics)

    assert scores["faithfulness"] == 0.5
    assert math.isnan(scores["context_recall"])


def test_rate_limit_stops_the_scoring() -> None:
    metrics = {"faithfulness": FakeMetric(make_api_error(429))}

    with pytest.raises(APIStatusError):
        helpers.score_sample(SAMPLE, metrics)


def test_checkpoint_round_trip(results_path) -> None:
    key = helpers.get_checkpoint_key("q", "a", {"chunk_size": 256})
    row = {"user_input": "q", "faithfulness": 1.0}

    assert helpers.load_checkpoint("test") == {}
    helpers.save_to_checkpoint("test", key, row)
    assert helpers.load_checkpoint("test") == {key: row}
    helpers.delete_checkpoint("test")
    assert helpers.load_checkpoint("test") == {}


def test_checkpoint_key_depends_on_the_parameters() -> None:
    small = helpers.get_checkpoint_key("q", "a", {"chunk_size": 256})
    large = helpers.get_checkpoint_key("q", "a", {"chunk_size": 512})

    assert small != large


def test_summary_averages_each_configuration(results_path) -> None:
    rows = [
        {"chunk_size": size, **dict.fromkeys(helpers.EVALUATION_METRICS, s)}
        for size, s in [(256, 0.0), (256, 1.0), (512, 1.0)]
    ]

    helpers.save_results(pd.DataFrame(rows), "test", ["chunk_size"])

    summary = pd.read_csv(next(results_path.glob("test_summary_*.csv")))
    assert summary["questions"].tolist() == [2, 1]
    assert summary["faithfulness"].tolist() == [0.5, 1.0]
