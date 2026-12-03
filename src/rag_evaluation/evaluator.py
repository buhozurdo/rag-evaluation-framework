"""Evaluation runner orchestrating retrieval and generation metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

from rag_evaluation.llm import LLMJudge
from rag_evaluation.metrics.generation import answer_relevancy, faithfulness
from rag_evaluation.metrics.retrieval import mrr, ndcg_at_k, precision_at_k, recall_at_k
from rag_evaluation.models import (
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    GoldenDataset,
    RAGResponse,
)


class Evaluator:
    """Runs deterministic retrieval and optional LLM generation evaluations."""

    def __init__(
        self,
        *,
        k_values: Sequence[int] = (5,),
        judge: LLMJudge | None = None,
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
        """Evaluate a RAG pipeline callable or pre-collected responses on ``dataset``."""
        response_map = self._resolve_responses(dataset, responses_or_pipeline)

        case_results: list[CaseEvaluation] = []
        metric_buckets: dict[str, list[float]] = defaultdict(list)
        latencies: list[float] = []

        for case in dataset.cases:
            response = response_map[case.id]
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

            if self.judge is not None:
                faith = faithfulness(response.answer, response.contexts, self.judge)
                relevancy = answer_relevancy(case.query, response.answer, self.judge)
                metrics["faithfulness"] = faith.score
                metrics["answer_relevancy"] = relevancy.score
                details["faithfulness_reason"] = faith.reason
                details["answer_relevancy_reason"] = relevancy.reason

            if response.latency_ms is not None:
                details["latency_ms"] = response.latency_ms
                latencies.append(response.latency_ms)

            for name, value in metrics.items():
                metric_buckets[name].append(value)

            case_results.append(
                CaseEvaluation(case_id=case.id, metrics=metrics, details=details)
            )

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

    @staticmethod
    def _resolve_responses(
        dataset: GoldenDataset,
        responses_or_pipeline: Sequence[RAGResponse] | Callable[[DatasetCase], RAGResponse],
    ) -> dict[str, RAGResponse]:
        if callable(responses_or_pipeline):
            resolved: dict[str, RAGResponse] = {}
            for case in dataset.cases:
                response = responses_or_pipeline(case)
                if response.case_id != case.id:
                    raise ValueError(
                        f"Pipeline returned case_id '{response.case_id}', expected '{case.id}'."
                    )
                resolved[case.id] = response
            return resolved

        by_id: dict[str, RAGResponse] = {}
        for response in responses_or_pipeline:
            if response.case_id in by_id:
                raise ValueError(f"Duplicate response for case_id '{response.case_id}'.")
            by_id[response.case_id] = response

        missing = [case.id for case in dataset.cases if case.id not in by_id]
        if missing:
            raise ValueError(f"Missing responses for dataset cases: {', '.join(missing)}")
        return by_id
