"""Numbers that cannot be a valid score, limit or count are rejected at the boundary."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from typing import Any

import pytest

from rag_evaluation import (
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    MetricResult,
    QualityGate,
    RAGResponse,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

NOT_NUMBERS = [math.nan, math.inf, -math.inf, True, False]


def _report(**fields: Any) -> EvaluationReport:
    return EvaluationReport(dataset_name="d", dataset_version="1", run_id="r", **fields)


FIELDS: dict[str, Callable[[Any], object]] = {
    "MetricResult.score": lambda v: MetricResult(name="m", score=v),
    "RAGResponse.latency_ms": lambda v: RAGResponse(case_id="a", latency_ms=v),
    "DatasetCase.relevance_scores": lambda v: DatasetCase(
        id="a", query="q", relevance_scores={"d": v}
    ),
    "CaseEvaluation.metrics": lambda v: CaseEvaluation(case_id="a", metrics={"m": v}),
    "EvaluationReport.summary": lambda v: _report(summary={"m": v}),
    "QualityGate.min_score": lambda v: QualityGate(metric="m", min_score=v),
    "QualityGate.max_regression": lambda v: QualityGate(metric="m", max_regression=v),
    "ndcg_at_k.relevance_scores": lambda v: ndcg_at_k(["d"], relevance_scores={"d": v}),
}


@pytest.mark.parametrize("value", NOT_NUMBERS, ids=str)
@pytest.mark.parametrize("field", FIELDS)
def test_non_finite_numbers_and_booleans_are_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        FIELDS[field](value)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [0, 0.0, 0.5, 1, 1.0])
def test_numbers_in_range_are_accepted(field: str, value: float) -> None:
    FIELDS[field](value)


@pytest.mark.parametrize("field", [f for f in FIELDS if "metrics" not in f and "summary" not in f])
def test_negative_numbers_are_rejected(field: str) -> None:
    with pytest.raises(ValueError):
        FIELDS[field](-0.1)


@pytest.mark.parametrize("k", [0, -1, 1.5, 2.0, True, math.nan, "3", None], ids=repr)
def test_counts_must_be_positive_integers(k: Any) -> None:
    for metric in (recall_at_k, precision_at_k, ndcg_at_k):
        if k is not None:
            with pytest.raises(ValueError, match="k must be a positive integer"):
                metric(["d"], ["d"], k=k)
    if k is not None:  # mrr treats None as "no limit"
        with pytest.raises(ValueError, match="k must be a positive integer"):
            mrr(["d"], ["d"], k=k)
    with pytest.raises(ValueError, match="k_values must be a positive integer"):
        Evaluator(k_values=(5, k))
    with pytest.raises(ValueError, match="max_concurrency must be a positive integer"):
        asyncio.run(Evaluator().aevaluate(GoldenDataset(name="d"), [], max_concurrency=k))


def test_integer_types_from_other_libraries_are_accepted() -> None:
    class Int64:
        def __index__(self) -> int:
            return 2

    assert Evaluator(k_values=(Int64(),)).k_values == (2,)  # type: ignore[arg-type]


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "null", "true"])
def test_reports_with_invalid_scores_do_not_load(literal: str) -> None:
    text = (
        '{"dataset_name": "d", "dataset_version": "1", "run_id": "r", '
        f'"summary": {{"m": {literal}}}}}'
    )
    with pytest.raises(ValueError):
        EvaluationReport.model_validate_json(text)


def test_valid_report_survives_a_round_trip() -> None:
    report = _report(summary={"m": 1 / 3}, cases=[CaseEvaluation(case_id="a", metrics={"m": 1})])
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report
