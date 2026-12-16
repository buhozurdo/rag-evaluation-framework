"""Evaluation runner orchestrating sync and async retrieval/generation metrics."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from uuid import uuid4

from rag_evaluation.llm import AsyncLLMJudge, LLMJudge
from rag_evaluation.metrics.generation import (
    aanswer_relevancy,
    afaithfulness,
    answer_relevancy,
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
    """Runs deterministic retrieval and optional LLM generation evaluations."""

    def __init__(
        self,
        *,
        k_values: Sequence[int] = (5,),
        judge: LLMJudge | AsyncLLMJudge | None = None,
        include_mrr: bool = True,
        include_ndcg: bool = True,
    ) -> None:
        deduped_ks = tuple(dict.fromkeys(k_values))
        if not deduped_ks or any(k <= 0 for k in deduped_ks):
            raise ValueError("k_values must be a non-empty sequence of positive integers.")
        self.k_values = deduped_ks
        self.judge = judge
        self.include_mrr = include_mrr
        self.include_ndcg = include_ndcg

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

        response_map = self._resolve_responses(dataset, responses_or_pipeline)
        case_results: list[CaseEvaluation] = []
        for case in dataset.cases:
            response = response_map[case.id]
            metrics, details = self._score_retrieval(case, response)
            if self.judge is not None and isinstance(self.judge, LLMJudge):
                faith = faithfulness(response.answer, response.contexts, self.judge)
                relevancy = answer_relevancy(case.query, response.answer, self.judge)
                self._record_generation_metrics(metrics, details, faith, relevancy)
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
        """Asynchronously evaluate a sync/async pipeline or responses with bounded concurrency."""
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be a positive integer, got {max_concurrency}.")

        precollected = (
            self._index_responses(dataset, responses_or_pipeline)
            if isinstance(responses_or_pipeline, Sequence)
            else None
        )
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _evaluate_case(case: DatasetCase) -> CaseEvaluation:
            async with semaphore:
                if precollected is not None:
                    response = precollected[case.id]
                else:
                    assert not isinstance(responses_or_pipeline, Sequence)
                    raw_response = responses_or_pipeline(case)
                    if isinstance(raw_response, RAGResponse):
                        response = raw_response
                    else:
                        response = await raw_response
                    if response.case_id != case.id:
                        raise ValueError(
                            f"Pipeline returned case_id '{response.case_id}', "
                            f"expected '{case.id}'."
                        )

                metrics, details = self._score_retrieval(case, response)
                if self.judge is not None:
                    faith, relevancy = await self._ascore_generation(case, response, self.judge)
                    self._record_generation_metrics(metrics, details, faith, relevancy)
                if response.latency_ms is not None:
                    details["latency_ms"] = response.latency_ms
                return CaseEvaluation(case_id=case.id, metrics=metrics, details=details)

        case_results = list(await asyncio.gather(*(_evaluate_case(c) for c in dataset.cases)))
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

    @staticmethod
    async def _ascore_generation(
        case: DatasetCase,
        response: RAGResponse,
        judge: LLMJudge | AsyncLLMJudge,
    ) -> tuple[MetricResult, MetricResult]:
        if isinstance(judge, AsyncLLMJudge):
            faith, relevancy = await asyncio.gather(
                afaithfulness(response.answer, response.contexts, judge),
                aanswer_relevancy(case.query, response.answer, judge),
            )
            return faith, relevancy
        faith = await asyncio.to_thread(faithfulness, response.answer, response.contexts, judge)
        relevancy = await asyncio.to_thread(
            answer_relevancy, case.query, response.answer, judge
        )
        return faith, relevancy

    @staticmethod
    def _record_generation_metrics(
        metrics: dict[str, float],
        details: dict[str, Any],
        faith: MetricResult,
        relevancy: MetricResult,
    ) -> None:
        metrics["faithfulness"] = faith.score
        metrics["answer_relevancy"] = relevancy.score
        details["faithfulness_reason"] = faith.reason
        details["answer_relevancy_reason"] = relevancy.reason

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
            response = responses_or_pipeline(case)
            if response.case_id != case.id:
                raise ValueError(
                    f"Pipeline returned case_id '{response.case_id}', expected '{case.id}'."
                )
            resolved[case.id] = response
        return resolved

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
