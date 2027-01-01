"""The public API is a contract: changing it must be a deliberate edit of this file."""

from __future__ import annotations

import inspect
import subprocess
import sys

import pytest

import rag_evaluation

PUBLIC_API = {
    "REPORT_SCHEMA_VERSION",
    "AnthropicJudge",
    "AsyncLLMJudge",
    "AsyncMetric",
    "CallableJudge",
    "CallableMetric",
    "CaseEvaluation",
    "DatasetCase",
    "EvaluationReport",
    "Evaluator",
    "GateResult",
    "GoldenDataset",
    "JudgeAgreement",
    "JudgeUsage",
    "LLMJudge",
    "Metric",
    "MetricResult",
    "OpenAIJudge",
    "QualityGate",
    "RAGResponse",
    "RegressionReport",
    "RunComparison",
    "StateAdapter",
    "__version__",
    "aanswer_correctness",
    "aanswer_relevancy",
    "acontext_precision",
    "acontext_recall",
    "afaithfulness",
    "answer_correctness",
    "answer_relevancy",
    "average_precision",
    "compare_reports",
    "context_precision",
    "context_recall",
    "evaluate_gates",
    "faithfulness",
    "judge_agreement",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
}


def test_exported_names() -> None:
    assert set(rag_evaluation.__all__) == PUBLIC_API
    assert len(rag_evaluation.__all__) == len(PUBLIC_API)


@pytest.mark.parametrize("name", sorted(PUBLIC_API))
def test_exported_name_exists_and_is_documented(name: str) -> None:
    value = getattr(rag_evaluation, name)
    if inspect.isclass(value) or inspect.isfunction(value):
        assert inspect.getdoc(value), f"{name} has no docstring"


def test_importing_the_package_loads_no_optional_dependency() -> None:
    code = (
        "import sys, rag_evaluation, rag_evaluation.cli; "
        "print([m for m in ('yaml', 'openai', 'anthropic') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr
