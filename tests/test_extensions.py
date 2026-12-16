"""Tests for the custom metric extension API."""

from __future__ import annotations

import asyncio
import math

import pytest

import rag_evaluation
from rag_evaluation import (
    AsyncMetric,
    CallableJudge,
    CallableMetric,
    DatasetCase,
    Evaluator,
    GoldenDataset,
    Metric,
    MetricResult,
    QualityGate,
    RAGResponse,
    evaluate_gates,
)


def _dataset() -> GoldenDataset:
    return GoldenDataset(
        name="ext",
        version="1",
        cases=[
            DatasetCase(id="a", query="q1", expected_doc_ids=["d1"]),
            DatasetCase(id="b", query="q2", expected_doc_ids=["d2"]),
        ],
    )


def _responses() -> list[RAGResponse]:
    return [
        RAGResponse(case_id="a", retrieved_doc_ids=["d1"], contexts=["c"], answer="short"),
        RAGResponse(
            case_id="b", retrieved_doc_ids=["d2"], contexts=["c"], answer="a longer answer"
        ),
    ]


class ShortAnswer:
    """User-defined sync metric (no framework base class needed)."""

    name = "short_answer"

    def score(self, case: DatasetCase, response: RAGResponse) -> float:
        return 1.0 if len(response.answer) <= 10 else 0.0


class AsyncLength:
    name = "async_length"

    async def ascore(self, case: DatasetCase, response: RAGResponse) -> MetricResult:
        await asyncio.sleep(0)
        return MetricResult(name=self.name, score=0.5, reason=f"len={len(response.answer)}")


def test_exports_and_protocols() -> None:
    for name in ("Metric", "AsyncMetric", "CallableMetric"):
        assert name in rag_evaluation.__all__
    assert isinstance(ShortAnswer(), Metric)
    assert isinstance(AsyncLength(), AsyncMetric)
    assert not isinstance(ShortAnswer(), AsyncMetric)


def test_custom_metric_in_report_and_gate() -> None:
    evaluator = Evaluator(k_values=(1,), metrics=[ShortAnswer()])
    report = evaluator.evaluate(_dataset(), _responses())
    assert report.summary["short_answer"] == pytest.approx(0.5)
    assert report.summary["recall@1"] == pytest.approx(1.0)
    assert [c.metrics["short_answer"] for c in report.cases] == [1.0, 0.0]
    result = evaluate_gates(report, [QualityGate(metric="short_answer", min_score=0.4)])
    assert result.passed
    assert not evaluate_gates(report, [QualityGate(metric="short_answer", min_score=0.9)]).passed


def test_coexists_with_judge_metrics_and_records_reason() -> None:
    judge = CallableJudge(lambda _p: '{"score": 0.9, "reason": "ok"}')
    metric = CallableMetric(
        "with_reason", lambda c, r: MetricResult(name="x", score=0.7, reason="because")
    )
    report = Evaluator(k_values=(1,), judge=judge, metrics=[metric]).evaluate(
        _dataset(), _responses()
    )
    assert report.summary["faithfulness"] == pytest.approx(0.9)
    assert report.summary["with_reason"] == pytest.approx(0.7)
    assert report.cases[0].details["with_reason_reason"] == "because"


def test_none_skips_case_in_summary() -> None:
    metric = CallableMetric("only_a", lambda c, r: 1.0 if c.id == "a" else None)
    report = Evaluator(k_values=(1,), metrics=[metric]).evaluate(_dataset(), _responses())
    assert "only_a" not in report.cases[1].metrics
    assert report.summary["only_a"] == pytest.approx(1.0)


def test_aevaluate_runs_sync_async_and_callable_metrics() -> None:
    async_fn = CallableMetric("async_fn", _async_half)
    evaluator = Evaluator(
        k_values=(1,), metrics=[ShortAnswer(), AsyncLength(), async_fn]
    )
    report = asyncio.run(evaluator.aevaluate(_dataset(), _responses()))
    assert report.summary["short_answer"] == pytest.approx(0.5)
    assert report.summary["async_length"] == pytest.approx(0.5)
    assert report.summary["async_fn"] == pytest.approx(0.25)
    assert report.cases[1].details["async_length_reason"] == "len=15"


async def _async_half(case: DatasetCase, response: RAGResponse) -> float:
    return 0.25


def test_async_only_metric_rejected_by_sync_evaluate() -> None:
    evaluator = Evaluator(k_values=(1,), metrics=[AsyncLength()])
    with pytest.raises(TypeError, match="async_length.*aevaluate"):
        evaluator.evaluate(_dataset(), _responses())


def test_callable_metric_async_function_rejected_by_sync_path() -> None:
    evaluator = Evaluator(k_values=(1,), metrics=[CallableMetric("m", _async_half)])
    with pytest.raises(TypeError, match="async function"):
        evaluator.evaluate(_dataset(), _responses())


@pytest.mark.parametrize("bad", ["x", True, math.nan, math.inf, 1.5, -0.1, [1]])
def test_invalid_results_fail_with_metric_name(bad: object) -> None:
    metric = CallableMetric("bad_metric", lambda c, r: bad)  # type: ignore[arg-type,return-value]
    with pytest.raises((TypeError, ValueError), match="bad_metric"):
        Evaluator(k_values=(1,), metrics=[metric]).evaluate(_dataset(), _responses())


def test_metric_exceptions_propagate() -> None:
    def boom(case: DatasetCase, response: RAGResponse) -> float:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        Evaluator(k_values=(1,), metrics=[CallableMetric("b", boom)]).evaluate(
            _dataset(), _responses()
        )


def test_name_validation() -> None:
    with pytest.raises(TypeError, match="name"):
        Evaluator(metrics=[object()])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="non-empty"):
        Evaluator(metrics=[CallableMetric("  ", lambda c, r: 1.0)])
    with pytest.raises(TypeError, match="score"):
        Evaluator(metrics=[type("N", (), {"name": "nomethod"})()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Duplicate"):
        Evaluator(metrics=[ShortAnswer(), ShortAnswer()])
    for reserved in ("faithfulness", "mrr", "recall@5", "ndcg@10", "context_recall"):
        with pytest.raises(ValueError, match="reserved"):
            Evaluator(metrics=[CallableMetric(reserved, lambda c, r: 1.0)])
    Evaluator(metrics=[CallableMetric("recall_custom", lambda c, r: 1.0)])


def test_no_custom_metrics_keeps_default_behaviour() -> None:
    report = Evaluator(k_values=(1,)).evaluate(_dataset(), _responses())
    assert set(report.summary) == {"recall@1", "precision@1", "ndcg@1", "mrr"}


def test_callable_metric_sync_function_works_with_ascore() -> None:
    metric = CallableMetric("sync_fn", lambda c, r: 0.3)
    evaluator = Evaluator(k_values=(1,), metrics=[metric])
    report = asyncio.run(evaluator.aevaluate(_dataset(), _responses()))
    assert report.summary["sync_fn"] == pytest.approx(0.3)


def test_callable_metric_awaitable_without_close_rejected_by_sync_path() -> None:
    class PlainAwaitable:
        def __await__(self):  # type: ignore[no-untyped-def]
            yield from ()
            return 0.5

    metric = CallableMetric("plain", lambda c, r: PlainAwaitable())  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="async function"):
        Evaluator(k_values=(1,), metrics=[metric]).evaluate(_dataset(), _responses())
