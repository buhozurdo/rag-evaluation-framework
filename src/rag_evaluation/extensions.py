"""Public extension API: custom per-case metrics that plug into ``Evaluator``.

A custom metric is any object with a string ``name`` and a ``score(case, response)``
method (sync), an ``async ascore(case, response)`` method (async), or both.
``Evaluator(metrics=[...])`` runs the metrics next to the built-in ones.

Contract
--------
* ``name`` must be a non-empty string, unique among the custom metrics, and must not
  collide with a built-in metric (``recall@k``, ``precision@k``, ``ndcg@k``, ``mrr``,
  ``faithfulness``, ``answer_relevancy``, ``answer_correctness``, ``context_precision``,
  ``context_recall``).
* ``score`` / ``ascore`` receive the :class:`~rag_evaluation.models.DatasetCase` and the
  :class:`~rag_evaluation.models.RAGResponse` of one case and return a finite number in
  ``[0.0, 1.0]``, a :class:`~rag_evaluation.models.MetricResult` in the same range, or
  ``None`` when the metric does not apply to that case (the case is then left out of that
  metric's summary average).
* A result that is not one of those fails with ``TypeError`` / ``ValueError`` naming the
  metric. Exceptions raised by the metric itself propagate unchanged.
* ``Evaluator.evaluate`` calls ``score``; ``Evaluator.aevaluate`` prefers ``ascore`` and
  otherwise runs ``score`` in a worker thread. A metric with only ``ascore`` cannot be used
  with ``evaluate``.
* A metric that needs an LLM judge receives it in its own constructor; the framework never
  injects one, so metrics stay provider-agnostic.
"""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Protocol, runtime_checkable

from rag_evaluation.models import DatasetCase, MetricResult, RAGResponse

MetricOutput = MetricResult | float | None

_BUILTIN_NAMES = frozenset(
    {
        "mrr",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    }
)
_BUILTIN_PATTERN = re.compile(r"^(recall|precision|ndcg)@\d+$")


@runtime_checkable
class Metric(Protocol):
    """Contract for a synchronous custom metric."""

    name: str

    def score(self, case: DatasetCase, response: RAGResponse) -> MetricOutput:
        """Score one case; return a value in [0, 1], a ``MetricResult`` or ``None``."""
        ...


@runtime_checkable
class AsyncMetric(Protocol):
    """Contract for an asynchronous custom metric."""

    name: str

    async def ascore(self, case: DatasetCase, response: RAGResponse) -> MetricOutput:
        """Score one case asynchronously; same return contract as ``Metric.score``."""
        ...


class CallableMetric:
    """Adapter wrapping a sync or async function ``(case, response) -> score``."""

    def __init__(
        self,
        name: str,
        fn: Callable[[DatasetCase, RAGResponse], MetricOutput | Awaitable[MetricOutput]],
    ) -> None:
        self.name = name
        self._fn = fn

    def score(self, case: DatasetCase, response: RAGResponse) -> MetricOutput:
        """Invoke the wrapped function synchronously."""
        result = self._fn(case, response)
        if isinstance(result, Awaitable):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            raise TypeError(
                f"Metric '{self.name}' wraps an async function; use ascore() or aevaluate()."
            )
        return result

    async def ascore(self, case: DatasetCase, response: RAGResponse) -> MetricOutput:
        """Invoke the wrapped function, awaiting the result if it is awaitable."""
        result = self._fn(case, response)
        if isinstance(result, Awaitable):
            return await result
        return result


def has_sync(metric: object) -> bool:
    """Return whether ``metric`` exposes a callable ``score``."""
    return callable(getattr(metric, "score", None))


def has_async(metric: object) -> bool:
    """Return whether ``metric`` exposes a callable ``ascore``."""
    return callable(getattr(metric, "ascore", None))


def validate_metrics(metrics: Iterable[object]) -> tuple[Metric | AsyncMetric, ...]:
    """Validate custom metrics and return them as a tuple.

    Raises ``TypeError`` for objects that do not follow the contract and ``ValueError``
    for empty, duplicate or reserved names.
    """
    validated: list[Metric | AsyncMetric] = []
    seen: set[str] = set()
    for metric in metrics:
        name = getattr(metric, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise TypeError("Custom metrics must define a non-empty string 'name'.")
        if not (has_sync(metric) or has_async(metric)):
            raise TypeError(f"Metric '{name}' must define score() and/or ascore().")
        if name in _BUILTIN_NAMES or _BUILTIN_PATTERN.match(name):
            raise ValueError(f"Metric name '{name}' is reserved for a built-in metric.")
        if name in seen:
            raise ValueError(f"Duplicate custom metric name '{name}'.")
        seen.add(name)
        validated.append(metric)  # type: ignore[arg-type]
    return tuple(validated)


def normalize_result(name: str, raw: object) -> MetricResult | None:
    """Convert a raw metric return value into a ``MetricResult`` (or ``None`` to skip)."""
    if raw is None:
        return None
    if isinstance(raw, MetricResult):
        score, reason = raw.score, raw.reason
    elif isinstance(raw, bool) or not isinstance(raw, int | float):
        raise TypeError(
            f"Metric '{name}' returned {type(raw).__name__}; expected a number in [0, 1], "
            "a MetricResult or None."
        )
    else:
        score, reason = float(raw), ""
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Metric '{name}' returned {score!r}; scores must be finite in [0, 1].")
    return MetricResult(name=name, score=score, reason=reason)
