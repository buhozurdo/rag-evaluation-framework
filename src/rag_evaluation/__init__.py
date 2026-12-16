"""RAG Evaluation Framework public API."""

from rag_evaluation.evaluator import Evaluator
from rag_evaluation.gates import GateResult, QualityGate, RegressionReport, evaluate_gates
from rag_evaluation.llm import (
    AnthropicJudge,
    AsyncLLMJudge,
    CallableJudge,
    LLMJudge,
    OpenAIJudge,
)
from rag_evaluation.metrics import (
    aanswer_relevancy,
    afaithfulness,
    answer_relevancy,
    faithfulness,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_evaluation.models import (
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    GoldenDataset,
    MetricResult,
    RAGResponse,
)

__version__ = "0.1.0"

__all__ = [
    "AnthropicJudge",
    "AsyncLLMJudge",
    "CallableJudge",
    "CaseEvaluation",
    "DatasetCase",
    "EvaluationReport",
    "Evaluator",
    "GateResult",
    "GoldenDataset",
    "LLMJudge",
    "MetricResult",
    "OpenAIJudge",
    "QualityGate",
    "RAGResponse",
    "RegressionReport",
    "__version__",
    "aanswer_relevancy",
    "afaithfulness",
    "answer_relevancy",
    "evaluate_gates",
    "faithfulness",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
