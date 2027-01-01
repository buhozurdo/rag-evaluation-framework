"""Evaluation runner orchestrating sync and async retrieval/generation metrics."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any
from uuid import uuid4

from rag_evaluation._concurrency import LimitedJudge, run_all
from rag_evaluation._validation import positive_int
from rag_evaluation.extensions import (
    AsyncMetric,
    Metric,
    has_async,
    has_sync,
    normalize_result,
    validate_metrics,
)
from rag_evaluation.llm import AsyncLLMJudge, LLMJudge
from rag_evaluation.metrics.generation import (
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


class Evaluator:
    """Runs deterministic retrieval and optional LLM generation evaluations.

    When a judge is configured, every case is scored for ``faithfulness`` and
    ``answer_relevancy``. Cases that carry a ``reference_answer`` are also scored for
    ``answer_correctness``, ``context_precision`` and ``context_recall`` unless
    ``include_reference_metrics`` is ``False``.

    ``metrics`` accepts custom per-case metrics (see :mod:`rag_evaluation.extensions`) that
    run alongside the built-in ones and appear in every report and quality gate.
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

    def evaluate(
        self,
        dataset: GoldenDataset,
        responses_or_pipeline: Sequence[RAGResponse] | Callable[[DatasetCase], RAGResponse],
        *,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EvaluationReport:
        """Evaluate a sync RAG pipeline callable or pre-collected responses on ``dataset``."""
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

        response_map = self._resolve_responses(dataset, responses_or_pipeline)
        case_results: list[CaseEvaluation] = []
        for case in dataset.cases:
            response = response_map[case.id]
            metrics, details = self._score_retrieval(case, response)
            if self.judge is not None and isinstance(self.judge, LLMJudge):
                generation = self._score_generation(case, response, self.judge)
                self._record_generation_metrics(metrics, details, generation)
            self._record_generation_metrics(metrics, details, self._score_custom(case, response))
            if response.latency_ms is not None:
                details["latency_ms"] = response.latency_ms
            case_results.append(CaseEvaluation(case_id=case.id, metrics=metrics, details=details))

        return self._build_report(dataset, case_results, run_id=run_id, metadata=metadata)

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
        """
        max_concurrency = positive_int(max_concurrency, "max_concurrency")

        precollected = (
            self._index_responses(dataset, responses_or_pipeline)
            if isinstance(responses_or_pipeline, Sequence)
            else None
        )
        case_slots = asyncio.Semaphore(max_concurrency)
        call_slots = asyncio.Semaphore(max_concurrency)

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
                        case, response, self.judge, call_slots
                    )
                    self._record_generation_metrics(metrics, details, generation)
                custom = await self._ascore_custom(case, response, call_slots)
                self._record_generation_metrics(metrics, details, custom)
                if response.latency_ms is not None:
                    details["latency_ms"] = response.latency_ms
                return CaseEvaluation(case_id=case.id, metrics=metrics, details=details)

        case_results = await run_all(_evaluate_case(case) for case in dataset.cases)
        return self._build_report(dataset, case_results, run_id=run_id, metadata=metadata)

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

    def _score_generation(
        self, case: DatasetCase, response: RAGResponse, judge: LLMJudge
    ) -> dict[str, MetricResult]:
        results = {
            "faithfulness": faithfulness(response.answer, response.contexts, judge),
            "answer_relevancy": answer_relevancy(case.query, response.answer, judge),
        }
        reference = self._reference_answer(case)
        if reference is not None:
            results["answer_correctness"] = answer_correctness(
                case.query, response.answer, reference, judge
            )
            results["context_precision"] = context_precision(
                case.query, response.contexts, reference, judge
            )
            results["context_recall"] = context_recall(response.contexts, reference, judge)
        return results

    async def _ascore_generation(
        self,
        case: DatasetCase,
        response: RAGResponse,
        judge: LLMJudge | AsyncLLMJudge,
        call_slots: asyncio.Semaphore,
    ) -> dict[str, MetricResult]:
        if not isinstance(judge, AsyncLLMJudge):
            # The thread makes its judge calls one after another, so it takes one slot.
            async with call_slots:
                return await asyncio.to_thread(self._score_generation, case, response, judge)

        judge = LimitedJudge(judge, call_slots)
        jobs: dict[str, Coroutine[Any, Any, MetricResult]] = {
            "faithfulness": afaithfulness(response.answer, response.contexts, judge),
            "answer_relevancy": aanswer_relevancy(case.query, response.answer, judge),
        }
        reference = self._reference_answer(case)
        if reference is not None:
            jobs["answer_correctness"] = aanswer_correctness(
                case.query, response.answer, reference, judge
            )
            jobs["context_precision"] = acontext_precision(
                case.query, response.contexts, reference, judge
            )
            jobs["context_recall"] = acontext_recall(response.contexts, reference, judge)
        scored = await run_all(jobs.values())
        return dict(zip(jobs, scored, strict=True))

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

        return EvaluationReport(
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            run_id=run_id or uuid4().hex[:12],
            summary=summary,
            cases=case_results,
            metadata=report_metadata,
        )

    @classmethod
    def _resolve_responses(
        cls,
        dataset: GoldenDataset,
        responses_or_pipeline: Sequence[RAGResponse] | Callable[[DatasetCase], RAGResponse],
    ) -> dict[str, RAGResponse]:
        if isinstance(responses_or_pipeline, Sequence):
            return cls._index_responses(dataset, responses_or_pipeline)

        resolved: dict[str, RAGResponse] = {}
        for case in dataset.cases:
            resolved[case.id] = cls._check_response(case, responses_or_pipeline(case))
        return resolved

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
