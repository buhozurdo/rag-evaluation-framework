"""RAG Evaluation Framework public API."""

from rag_evaluation.adapters import StateAdapter
from rag_evaluation.agreement import JudgeAgreement, judge_agreement
from rag_evaluation.comparison import RunComparison, compare_reports
from rag_evaluation.evaluator import Evaluator
from rag_evaluation.extensions import AsyncMetric, CallableMetric, Metric
from rag_evaluation.gates import GateResult, QualityGate, RegressionReport, evaluate_gates
from rag_evaluation.llm import (
    AnthropicJudge,
    AsyncLLMJudge,
    CallableJudge,
    JudgeUsage,
    LLMJudge,
    OpenAIJudge,
)
from rag_evaluation.metrics import (
    aanswer_correctness,
    aanswer_relevancy,
    acontext_precision,
    acontext_recall,
    afaithfulness,
    answer_correctness,
    answer_relevancy,
    average_precision,
    context_precision,
    context_recall,
    faithfulness,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_evaluation.models import (
    REPORT_SCHEMA_VERSION,
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    GoldenDataset,
    MetricResult,
    RAGResponse,
)

__version__ = "0.4.0"

__all__ = [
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
]
