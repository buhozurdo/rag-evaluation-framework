"""The concurrency, ordering, failure and cancellation guarantees of ``aevaluate``."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from rag_evaluation import (
    CallableJudge,
    CallableMetric,
    DatasetCase,
    Evaluator,
    GoldenDataset,
    RAGResponse,
)

VERDICT = '{"score": 1.0, "verdicts": [1], "reason": "ok"}'


class Gauge:
    """Counts how many calls are in progress, from tasks or threads."""

    def __init__(self) -> None:
        self.active = self.peak = self.finished = 0
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def __exit__(self, *_exc: object) -> None:
        with self._lock:
            self.active -= 1
            self.finished += 1


def _dataset(size: int) -> GoldenDataset:
    return GoldenDataset(
        name="async",
        cases=[DatasetCase(id=f"c{i}", query="q", reference_answer="r") for i in range(size)],
    )


def _response(case: DatasetCase) -> RAGResponse:
    return RAGResponse(case_id=case.id, contexts=["context"], answer="answer")


@pytest.mark.parametrize("limit", [1, 3])
def test_limit_applies_to_pipelines_and_to_judge_calls(limit: int) -> None:
    pipelines, calls = Gauge(), Gauge()

    async def pipeline(case: DatasetCase) -> RAGResponse:
        with pipelines:
            await asyncio.sleep(0.002)
            return _response(case)

    async def judge(_prompt: str) -> str:
        with calls:
            await asyncio.sleep(0.002)
            return VERDICT

    async def custom(_case: DatasetCase, _response: RAGResponse) -> float:
        with calls:
            await asyncio.sleep(0.002)
            return 1.0

    evaluator = Evaluator(
        judge=CallableJudge(judge),
        metrics=[CallableMetric("one", custom), CallableMetric("two", custom)],
    )
    asyncio.run(evaluator.aevaluate(_dataset(6), pipeline, max_concurrency=limit))
    assert pipelines.peak == limit
    assert calls.peak == limit
    assert calls.finished == 6 * 7  # Five judge metrics and two custom ones per case.


def test_limit_applies_to_sync_judges_and_metrics_in_threads() -> None:
    calls = Gauge()

    class SyncJudge:
        def complete(self, _prompt: str) -> str:
            with calls:
                time.sleep(0.002)
                return VERDICT

    class SyncMetric:
        name = "sync_metric"

        def score(self, _case: DatasetCase, _response: RAGResponse) -> float:
            with calls:
                time.sleep(0.002)
                return 1.0

    evaluator = Evaluator(judge=SyncJudge(), metrics=[SyncMetric()])
    asyncio.run(
        evaluator.aevaluate(_dataset(6), [_response(c) for c in _dataset(6).cases],
                            max_concurrency=2)
    )
    assert calls.peak == 2
    assert calls.finished == 6 * 6


def test_report_keeps_dataset_order() -> None:
    async def pipeline(case: DatasetCase) -> RAGResponse:
        await asyncio.sleep(0.01 if case.id == "c0" else 0)
        return _response(case)

    report = asyncio.run(Evaluator().aevaluate(_dataset(4), pipeline))
    assert [case.case_id for case in report.cases] == ["c0", "c1", "c2", "c3"]


@pytest.mark.parametrize("where", ["pipeline", "judge", "metric"])
def test_a_failure_cancels_the_rest_and_is_raised_unchanged(where: str) -> None:
    error = RuntimeError("boom")
    waiting = Gauge()

    async def step(name: str, case_id: str) -> None:
        if name != where:
            return
        if case_id == "c1":
            await asyncio.sleep(0)
            raise error
        with waiting:
            await asyncio.sleep(60)

    async def pipeline(case: DatasetCase) -> RAGResponse:
        await step("pipeline", case.id)
        return RAGResponse(case_id=case.id, contexts=["context"], answer=case.id)

    async def judge(prompt: str) -> str:
        await step("judge", "c1" if "\nc1\n" in prompt else "other")
        return VERDICT

    async def metric(case: DatasetCase, _response: RAGResponse) -> float:
        await step("metric", case.id)
        return 1.0

    async def run() -> None:
        evaluator = Evaluator(
            judge=CallableJudge(judge), metrics=[CallableMetric("custom", metric)]
        )
        with pytest.raises(RuntimeError) as caught:
            await evaluator.aevaluate(_dataset(3), pipeline)
        assert caught.value is error
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())
    assert waiting.active == 0


def test_cancelling_leaves_no_task_running() -> None:
    running = Gauge()

    async def pipeline(_case: DatasetCase) -> RAGResponse:
        with running:
            await asyncio.sleep(60)
        raise AssertionError("unreachable")

    async def run() -> None:
        task = asyncio.create_task(Evaluator().aevaluate(_dataset(3), pipeline))
        while running.active < 3:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())
    assert running.active == 0


def _wrong_type(_case: DatasetCase) -> Any:
    return {"answer": "x"}


def _wrong_case(_case: DatasetCase) -> RAGResponse:
    return RAGResponse(case_id="other")


@pytest.mark.parametrize(
    ("pipeline", "error", "match"),
    [
        (_wrong_type, TypeError, "returned dict for case 'c0', expected a RAGResponse"),
        (_wrong_case, ValueError, "case_id 'other', expected 'c0'"),
    ],
)
def test_sync_and_async_reject_the_same_responses(
    pipeline: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        Evaluator().evaluate(_dataset(1), pipeline)
    with pytest.raises(error, match=match):
        asyncio.run(Evaluator().aevaluate(_dataset(1), pipeline))


def test_evaluate_points_async_pipelines_to_aevaluate() -> None:
    async def pipeline(case: DatasetCase) -> RAGResponse:
        return _response(case)

    with pytest.raises(TypeError, match="use aevaluate"):
        Evaluator().evaluate(_dataset(1), pipeline)  # type: ignore[arg-type]

    class Future:
        def __await__(self) -> Any: ...

    with pytest.raises(TypeError, match="use aevaluate"):
        Evaluator().evaluate(_dataset(1), lambda _case: Future())  # type: ignore[arg-type,return-value]
