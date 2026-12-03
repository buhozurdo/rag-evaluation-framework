"""LLM-based generation evaluation metrics (Faithfulness and Answer Relevancy)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from rag_evaluation.llm import LLMJudge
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


def _run_judge_metric(name: str, prompt: str, judge: LLMJudge) -> MetricResult:
    raw = judge.complete(prompt)
    score, reason = parse_judge_json(raw)
    return MetricResult(name=name, score=score, reason=reason)


def faithfulness(
    answer: str,
    contexts: Sequence[str],
    judge: LLMJudge,
) -> MetricResult:
    """Measure how strictly ``answer`` is grounded in ``contexts`` (0.0 to 1.0)."""
    if not answer.strip():
        return MetricResult(name="faithfulness", score=0.0, reason="Empty answer.")
    non_empty_contexts = [ctx.strip() for ctx in contexts if ctx.strip()]
    if not non_empty_contexts:
        return MetricResult(name="faithfulness", score=0.0, reason="No context provided.")

    formatted_contexts = "\n\n".join(
        f"[Context {idx}]\n{ctx}" for idx, ctx in enumerate(non_empty_contexts, start=1)
    )
    prompt = (
        "You are evaluating RAG faithfulness.\n"
        "Score from 0.0 to 1.0 the fraction of claims in the Answer that are "
        "directly supported by the Contexts (1.0 = fully grounded, 0.0 = unsupported).\n"
        'Respond strictly with JSON: {"score": <float>, "reason": "<brief explanation>"}.\n\n'
        f"Contexts:\n{formatted_contexts}\n\n"
        f"Answer:\n{answer}"
    )
    return _run_judge_metric("faithfulness", prompt, judge)


def answer_relevancy(
    query: str,
    answer: str,
    judge: LLMJudge,
) -> MetricResult:
    """Measure how directly and completely ``answer`` addresses ``query`` (0.0 to 1.0)."""
    if not answer.strip():
        return MetricResult(name="answer_relevancy", score=0.0, reason="Empty answer.")

    prompt = (
        "You are evaluating RAG answer relevancy.\n"
        "Score from 0.0 to 1.0 how directly and completely the Answer addresses the Query "
        "(1.0 = fully relevant, 0.0 = irrelevant).\n"
        'Respond strictly with JSON: {"score": <float>, "reason": "<brief explanation>"}.\n\n'
        f"Query:\n{query}\n\n"
        f"Answer:\n{answer}"
    )
    return _run_judge_metric("answer_relevancy", prompt, judge)
