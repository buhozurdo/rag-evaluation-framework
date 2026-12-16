"""LLM-based generation evaluation metrics (faithfulness, relevancy, correctness, context)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from rag_evaluation.llm import AsyncLLMJudge, LLMJudge
from rag_evaluation.models import MetricResult

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_judge_json(raw: str) -> tuple[float, str]:
    """Parse ``{"score": float, "reason": str}`` from an LLM judge response."""
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    payload: Any
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"Judge response did not contain valid JSON: {raw!r}") from None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Judge response contained malformed JSON: {raw!r}") from exc

    if not isinstance(payload, dict) or "score" not in payload:
        raise ValueError(f"Judge JSON must be an object with a 'score' field: {raw!r}")

    raw_score = payload["score"]
    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
        raise ValueError(f"Judge 'score' must be numeric, got {raw_score!r}")

    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(f"Judge 'score' must be finite, got {raw_score!r}")

    clamped = max(0.0, min(1.0, score))
    reason = str(payload.get("reason", ""))
    return clamped, reason


def _build_metric_result(name: str, raw: str) -> MetricResult:
    score, reason = parse_judge_json(raw)
    return MetricResult(name=name, score=score, reason=reason)


def _prepare_faithfulness(
    answer: str, contexts: Sequence[str]
) -> MetricResult | str:
    if not answer.strip():
        return MetricResult(name="faithfulness", score=0.0, reason="Empty answer.")
    non_empty_contexts = [ctx.strip() for ctx in contexts if ctx.strip()]
    if not non_empty_contexts:
        return MetricResult(name="faithfulness", score=0.0, reason="No context provided.")

    formatted_contexts = "\n\n".join(
        f"[Context {idx}]\n{ctx}" for idx, ctx in enumerate(non_empty_contexts, start=1)
    )
    return (
        "You are evaluating RAG faithfulness.\n"
        "Score from 0.0 to 1.0 the fraction of claims in the Answer that are "
        "directly supported by the Contexts (1.0 = fully grounded, 0.0 = unsupported).\n"
        'Respond strictly with JSON: {"score": <float>, "reason": "<brief explanation>"}.\n\n'
        f"Contexts:\n{formatted_contexts}\n\n"
        f"Answer:\n{answer}"
    )


def _prepare_answer_relevancy(query: str, answer: str) -> MetricResult | str:
    if not answer.strip():
        return MetricResult(name="answer_relevancy", score=0.0, reason="Empty answer.")
    return (
        "You are evaluating RAG answer relevancy.\n"
        "Score from 0.0 to 1.0 how directly and completely the Answer addresses the Query "
        "(1.0 = fully relevant, 0.0 = irrelevant).\n"
        'Respond strictly with JSON: {"score": <float>, "reason": "<brief explanation>"}.\n\n'
        f"Query:\n{query}\n\n"
        f"Answer:\n{answer}"
    )


def _prepare_answer_correctness(
    query: str, answer: str, reference_answer: str
) -> MetricResult | str:
    if not answer.strip():
        return MetricResult(name="answer_correctness", score=0.0, reason="Empty answer.")
    if not reference_answer.strip():
        raise ValueError("answer_correctness requires a non-empty reference_answer.")
    return (
        "You are evaluating RAG answer correctness.\n"
        "Compare the Answer with the Reference Answer for the given Query. Score from 0.0 "
        "to 1.0 how factually correct and complete the Answer is with respect to the "
        "Reference (1.0 = every key fact matches with no contradictions, 0.0 = wrong or "
        "contradictory). Penalize missing key facts and claims that contradict the Reference; "
        "ignore differences in wording or style.\n"
        'Respond strictly with JSON: {"score": <float>, "reason": "<brief explanation>"}.\n\n'
        f"Query:\n{query}\n\n"
        f"Reference Answer:\n{reference_answer}\n\n"
        f"Answer:\n{answer}"
    )


def faithfulness(
    answer: str,
    contexts: Sequence[str],
    judge: LLMJudge,
) -> MetricResult:
    """Measure how strictly ``answer`` is grounded in ``contexts`` (0.0 to 1.0)."""
    prepared = _prepare_faithfulness(answer, contexts)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("faithfulness", judge.complete(prepared))


async def afaithfulness(
    answer: str,
    contexts: Sequence[str],
    judge: AsyncLLMJudge,
) -> MetricResult:
    """Asynchronously measure how strictly ``answer`` is grounded in ``contexts``."""
    prepared = _prepare_faithfulness(answer, contexts)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("faithfulness", await judge.acomplete(prepared))


def answer_relevancy(
    query: str,
    answer: str,
    judge: LLMJudge,
) -> MetricResult:
    """Measure how directly and completely ``answer`` addresses ``query`` (0.0 to 1.0)."""
    prepared = _prepare_answer_relevancy(query, answer)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("answer_relevancy", judge.complete(prepared))


async def aanswer_relevancy(
    query: str,
    answer: str,
    judge: AsyncLLMJudge,
) -> MetricResult:
    """Asynchronously measure how directly ``answer`` addresses ``query``."""
    prepared = _prepare_answer_relevancy(query, answer)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("answer_relevancy", await judge.acomplete(prepared))


def answer_correctness(
    query: str,
    answer: str,
    reference_answer: str,
    judge: LLMJudge,
) -> MetricResult:
    """Measure factual agreement of ``answer`` with ``reference_answer`` (0.0 to 1.0).

    Raises:
        ValueError: If ``reference_answer`` is empty.
    """
    prepared = _prepare_answer_correctness(query, answer, reference_answer)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("answer_correctness", judge.complete(prepared))


async def aanswer_correctness(
    query: str,
    answer: str,
    reference_answer: str,
    judge: AsyncLLMJudge,
) -> MetricResult:
    """Asynchronously measure factual agreement of ``answer`` with ``reference_answer``."""
    prepared = _prepare_answer_correctness(query, answer, reference_answer)
    if isinstance(prepared, MetricResult):
        return prepared
    return _build_metric_result("answer_correctness", await judge.acomplete(prepared))
