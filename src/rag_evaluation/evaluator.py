"""Evaluation runner orchestrating sync and async retrieval/generation metrics."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Any
from uuid import uuid4

from rag_evaluation._concurrency import run_all
from rag_evaluation._judging import CallCounter, CountingJudge, LimitedJudge, aretry, retry
from rag_evaluation._validation import positive_int, whole_number
from rag_evaluation.extensions import (
    AsyncMetric,
    Metric,
    has_async,
    has_sync,
    normalize_result,
    validate_metrics,
)
from rag_evaluation.llm import AsyncLLMJudge, JudgeUsage, LLMJudge
from rag_evaluation.metrics.generation import (
    JUDGE_PROMPT_VERSION,
    aanswer_correctness,
    aanswer_relevancy,
    acontext_precision,
    acontext_recall,
    afaithfulness,
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from rag_evaluation.metrics.retrieval import mrr, ndcg_at_k, precision_at_k, recall_at_k
from rag_evaluation.models import (
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    GoldenDataset,
    MetricResult,
    RAGResponse,
)

_JUDGE_METRICS: dict[str, Callable[..., MetricResult]] = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "answer_correctness": answer_correctness,
    "context_precision": context_precision,
    "context_recall": context_recall,
}
_ASYNC_JUDGE_METRICS: dict[str, Callable[..., Awaitable[MetricResult]]] = {
    "faithfulness": afaithfulness,
    "answer_relevancy": aanswer_relevancy,
    "answer_correctness": aanswer_correctness,
    "context_precision": acontext_precision,
    "context_recall": acontext_recall,
}


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Percentile of a non-empty sequence, interpolating between the two closest values."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class Evaluator:
    """Runs deterministic retrieval and optional LLM generation evaluations.

    When a judge is configured, every case is scored for ``faithfulness`` and
    ``answer_relevancy``. Cases that carry a ``reference_answer`` are also scored for
    ``answer_correctness``, ``context_precision`` and ``context_recall`` unless
    ``include_reference_metrics`` is ``False``.

    ``metrics`` accepts custom per-case metrics (see :mod:`rag_evaluation.extensions`) that
    run alongside the built-in ones and appear in every report and quality gate.

    ``judge_retries`` repeats a built-in judge metric that fails, for example because of a
    rate limit or a reply that is not valid JSON, waiting longer before each attempt.
    Custom metrics handle their own retries.
    """

    def __init__(
        self,
        *,
        k_values: Sequence[int] = (5,),
        judge: LLMJudge | AsyncLLMJudge | None = None,
        include_mrr: bool = True,
        include_ndcg: bool = True,
        include_reference_metrics: bool = True,
        metrics: Sequence[Metric | AsyncMetric] = (),
        judge_retries: int = 0,
    ) -> None:
        checked_ks = (positive_int(k, "Each item in k_values") for k in k_values)
        deduped_ks = tuple(dict.fromkeys(checked_ks))
        if not deduped_ks:
            raise ValueError("k_values must contain at least one positive integer.")
        self.k_values = deduped_ks
        self.judge = judge
        self.include_mrr = include_mrr
        self.include_ndcg = include_ndcg
        self.include_reference_metrics = include_reference_metrics
        self.metrics = validate_metrics(metrics)
        self.judge_retries = whole_number(judge_retries, "judge_retries", minimum=0)

    def evaluate(
        self,
        dataset: GoldenDataset,
        responses_or_pipeline: Sequence[RAGResponse] | Callable[[DatasetCase], RAGResponse],
        *,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        continue_on_error: bool = False,
    ) -> EvaluationReport:
        """Evaluate ``dataset`` with a sync pipeline, or with pre-collected responses.

        With ``continue_on_error``, a case whose pipeline, judge or metric raises is
        recorded in ``CaseEvaluation.error`` and the run goes on. That case has no scores
        and does not count in the averages, so ``evaluate_gates`` fails by default when a
        report has failed cases.
        """
        if self.judge is not None and not isinstance(self.judge, LLMJudge):
            raise TypeError(
                "Configured judge does not implement synchronous complete(); use aevaluate()."
            )
        async_only = [m.name for m in self.metrics if not has_sync(m)]
        if async_only:
            raise TypeError(
                f"Custom metrics {', '.join(async_only)} only implement ascore(); "
                "use aevaluate()."
            )

        precollected = (
            self._index_responses(dataset, responses_or_pipeline)
            if isinstance(responses_or_pipeline, Sequence)
            else None
        )
        calls = CallCounter()
        usage_before = self._judge_usage()
        judge = CountingJudge(self.judge, calls) if self.judge is not None else None

        def _evaluate_case(case: DatasetCase) -> CaseEvaluation:
            if precollected is not None:
                response = precollected[case.id]
            else:
                assert not isinstance(responses_or_pipeline, Sequence)
                response = self._check_response(case, responses_or_pipeline(case))
            metrics, details = self._score_retrieval(case, response)
            if judge is not None:
                generation = self._score_generation(case, response, judge)
                self._record_generation_metrics(metrics, details, generation)
            self._record_generation_metrics(metrics, details, self._score_custom(case, response))
            if response.latency_ms is not None:
                details["latency_ms"] = response.latency_ms
            return CaseEvaluation(case_id=case.id, metrics=metrics, details=details)

        case_results: list[CaseEvaluation] = []
        for case in dataset.cases:
            try:
                case_results.append(_evaluate_case(case))
            except Exception as exc:
                if not continue_on_error:
                    raise
                case_results.append(self._failed_case(case, exc))

        return self._build_report(
            dataset,
            case_results,
            run_id=run_id,
            metadata={**(metadata or {}), **self._judge_metadata(calls, usage_before)},
        )

    async def aevaluate(
        self,
        dataset: GoldenDataset,
        responses_or_pipeline: (
            Sequence[RAGResponse]
            | Callable[[DatasetCase], RAGResponse | Awaitable[RAGResponse]]
        ),
        *,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_concurrency: int = 10,
        continue_on_error: bool = False,
    ) -> EvaluationReport:
        """Evaluate ``dataset`` with a sync or async pipeline, or pre-collected responses.

        ``max_concurrency`` limits two things separately: how many cases are in progress
        at once, which includes their pipeline call, and how many judge or custom metric
        calls run at once across all cases. A synchronous judge or metric runs in a worker
        thread. A synchronous pipeline runs in the event loop and blocks it.

        Cases appear in the report in dataset order, whatever order they finish in. If a
        case fails or the call is cancelled, the remaining work is cancelled and awaited
        before the exception propagates. Worker threads cannot be interrupted: a
        synchronous call that already started finishes in the background.

        ``continue_on_error`` works as in :meth:`evaluate`.
        """
        max_concurrency = positive_int(max_concurrency, "max_concurrency")

        precollected = (
            self._index_responses(dataset, responses_or_pipeline)
            if isinstance(responses_or_pipeline, Sequence)
            else None
        )
        case_slots = asyncio.Semaphore(max_concurrency)
        call_slots = asyncio.Semaphore(max_concurrency)
        calls = CallCounter()
        usage_before = self._judge_usage()

        async def _evaluate_case(case: DatasetCase) -> CaseEvaluation:
            async with case_slots:
                if precollected is not None:
                    response = precollected[case.id]
                else:
                    assert not isinstance(responses_or_pipeline, Sequence)
                    raw = responses_or_pipeline(case)
                    if isinstance(raw, Awaitable):
                        raw = await raw
                    response = self._check_response(case, raw)

                metrics, details = self._score_retrieval(case, response)
                if self.judge is not None:
                    generation = await self._ascore_generation(
                        case, response, self.judge, calls, call_slots
                    )
                    self._record_generation_metrics(metrics, details, generation)
                custom = await self._ascore_custom(case, response, call_slots)
                self._record_generation_metrics(metrics, details, custom)
                if response.latency_ms is not None:
                    details["latency_ms"] = response.latency_ms
                return CaseEvaluation(case_id=case.id, metrics=metrics, details=details)

        async def _evaluate_or_record(case: DatasetCase) -> CaseEvaluation:
            try:
                return await _evaluate_case(case)
            except Exception as exc:
                if not continue_on_error:
                    raise
                return self._failed_case(case, exc)

        case_results = await run_all(_evaluate_or_record(case) for case in dataset.cases)
        return self._build_report(
            dataset,
            case_results,
            run_id=run_id,
            metadata={**(metadata or {}), **self._judge_metadata(calls, usage_before)},
        )

    @staticmethod
    def _failed_case(case: DatasetCase, exc: Exception) -> CaseEvaluation:
        return CaseEvaluation(case_id=case.id, error=f"{type(exc).__name__}: {exc}")

    def _judge_usage(self) -> JudgeUsage | None:
        usage = getattr(self.judge, "usage", None)
        return usage if isinstance(usage, JudgeUsage) else None

    def _judge_metadata(
        self, calls: CallCounter, usage_before: JudgeUsage | None
    ) -> dict[str, Any]:
        if self.judge is None:
            return {}
        values: dict[str, Any] = {
            "judge_calls": calls.value,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
        }
        model = getattr(self.judge, "model", None)
        if isinstance(model, str):
            values["judge_model"] = model
        usage = self._judge_usage()
        if usage is not None and usage_before is not None:
            values["judge_input_tokens"] = usage.input_tokens - usage_before.input_tokens
            values["judge_output_tokens"] = usage.output_tokens - usage_before.output_tokens
        return values

    def _score_retrieval(
        self, case: DatasetCase, response: RAGResponse
    ) -> tuple[dict[str, float], dict[str, Any]]:
        metrics: dict[str, float] = {}
        details: dict[str, Any] = {}
        relevant_ids = list(
            dict.fromkeys(
                [
                    *case.expected_doc_ids,
                    *(doc_id for doc_id, score in case.relevance_scores.items() if score > 0.0),
                ]
            )
        )
        if relevant_ids:
            for k in self.k_values:
                metrics[f"recall@{k}"] = recall_at_k(
                    response.retrieved_doc_ids, relevant_ids, k=k
                )
                metrics[f"precision@{k}"] = precision_at_k(
                    response.retrieved_doc_ids, relevant_ids, k=k
                )
                if self.include_ndcg:
                    metrics[f"ndcg@{k}"] = ndcg_at_k(
                        response.retrieved_doc_ids,
                        relevant_ids,
                        k=k,
                        relevance_scores=case.relevance_scores or None,
                    )
            if self.include_mrr:
                metrics["mrr"] = mrr(response.retrieved_doc_ids, relevant_ids)
        return metrics, details

    def _score_custom(self, case: DatasetCase, response: RAGResponse) -> dict[str, MetricResult]:
        results: dict[str, MetricResult] = {}
        for metric in self.metrics:
            normalized = normalize_result(metric.name, metric.score(case, response))  # type: ignore[union-attr]
            if normalized is not None:
                results[metric.name] = normalized
        return results

    async def _ascore_custom(
        self, case: DatasetCase, response: RAGResponse, call_slots: asyncio.Semaphore
    ) -> dict[str, MetricResult]:
        async def _run(metric: Metric | AsyncMetric) -> MetricResult | None:
            async with call_slots:
                if has_async(metric):
                    raw = await metric.ascore(case, response)  # type: ignore[union-attr]
                else:
                    raw = await asyncio.to_thread(metric.score, case, response)  # type: ignore[union-attr]
            return normalize_result(metric.name, raw)

        scored = await run_all(_run(m) for m in self.metrics)
        return {m.name: r for m, r in zip(self.metrics, scored, strict=True) if r is not None}

    def _reference_answer(self, case: DatasetCase) -> str | None:
        if not self.include_reference_metrics or case.reference_answer is None:
            return None
        return case.reference_answer if case.reference_answer.strip() else None

    def _generation_arguments(
        self, case: DatasetCase, response: RAGResponse
    ) -> dict[str, tuple[Any, ...]]:
        """Arguments, before the judge, of each judge metric that applies to ``case``."""
        arguments: dict[str, tuple[Any, ...]] = {
            "faithfulness": (response.answer, response.contexts),
            "answer_relevancy": (case.query, response.answer),
        }
        reference = self._reference_answer(case)
        if reference is not None:
            arguments["answer_correctness"] = (case.query, response.answer, reference)
            arguments["context_precision"] = (case.query, response.contexts, reference)
            arguments["context_recall"] = (response.contexts, reference)
        return arguments

    def _score_generation(
        self, case: DatasetCase, response: RAGResponse, judge: LLMJudge
    ) -> dict[str, MetricResult]:
        return {
            name: retry(partial(_JUDGE_METRICS[name], *args, judge), self.judge_retries)
            for name, args in self._generation_arguments(case, response).items()
        }

    async def _ascore_generation(
        self,
        case: DatasetCase,
        response: RAGResponse,
        judge: LLMJudge | AsyncLLMJudge,
        calls: CallCounter,
        call_slots: asyncio.Semaphore,
    ) -> dict[str, MetricResult]:
        if not isinstance(judge, AsyncLLMJudge):
            # The thread makes its judge calls one after another, so it takes one slot.
            async with call_slots:
                return await asyncio.to_thread(
                    self._score_generation, case, response, CountingJudge(judge, calls)
                )

        limited = LimitedJudge(judge, calls, call_slots)
        arguments = self._generation_arguments(case, response)
        scored = await run_all(
            aretry(partial(_ASYNC_JUDGE_METRICS[name], *args, limited), self.judge_retries)
            for name, args in arguments.items()
        )
        return dict(zip(arguments, scored, strict=True))

    @staticmethod
    def _record_generation_metrics(
        metrics: dict[str, float],
        details: dict[str, Any],
        results: dict[str, MetricResult],
    ) -> None:
        for name, result in results.items():
            metrics[name] = result.score
            details[f"{name}_reason"] = result.reason

    @staticmethod
    def _build_report(
        dataset: GoldenDataset,
        case_results: list[CaseEvaluation],
        *,
        run_id: str | None,
        metadata: dict[str, Any] | None,
    ) -> EvaluationReport:
        metric_buckets: dict[str, list[float]] = defaultdict(list)
        latencies: list[float] = []
        for case_eval in case_results:
            for name, value in case_eval.metrics.items():
                metric_buckets[name].append(value)
            latency = case_eval.details.get("latency_ms")
            if isinstance(latency, int | float):
                latencies.append(float(latency))

        summary = {
            name: sum(values) / len(values)
            for name, values in metric_buckets.items()
            if values
        }
        report_metadata = dict(metadata or {})
        if latencies:
            report_metadata["avg_latency_ms"] = sum(latencies) / len(latencies)
            report_metadata["p50_latency_ms"] = _percentile(latencies, 0.50)
            report_metadata["p95_latency_ms"] = _percentile(latencies, 0.95)

        return EvaluationReport(
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            run_id=run_id or uuid4().hex[:12],
            summary=summary,
            cases=case_results,
            metadata=report_metadata,
        )

    @staticmethod
    def _check_response(case: DatasetCase, response: object) -> RAGResponse:
        if isinstance(response, Awaitable):
            close = getattr(response, "close", None)
            if callable(close):
                close()
            raise TypeError("The pipeline is asynchronous; use aevaluate().")
        if not isinstance(response, RAGResponse):
            raise TypeError(
                f"Pipeline returned {type(response).__name__} for case '{case.id}', expected a "
                "RAGResponse. StateAdapter can convert other objects."
            )
        if response.case_id != case.id:
            raise ValueError(
                f"Pipeline returned case_id '{response.case_id}', expected '{case.id}'."
            )
        return response

    @staticmethod
    def _index_responses(
        dataset: GoldenDataset,
        responses: Sequence[RAGResponse],
    ) -> dict[str, RAGResponse]:
        by_id: dict[str, RAGResponse] = {}
        for response in responses:
            if response.case_id in by_id:
                raise ValueError(f"Duplicate response for case_id '{response.case_id}'.")
            by_id[response.case_id] = response

        missing = [case.id for case in dataset.cases if case.id not in by_id]
        if missing:
            raise ValueError(f"Missing responses for dataset cases: {', '.join(missing)}")
        return by_id
