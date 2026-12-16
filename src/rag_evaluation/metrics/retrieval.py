"""Deterministic information-retrieval metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet


def _dedupe_top_k(retrieved_ids: Sequence[str], k: int | None) -> list[str]:
    if k is not None and k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")
    return list(dict.fromkeys(retrieved_ids))[:k]


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | AbstractSet[str],
    k: int = 5,
) -> float:
    """Fraction of relevant documents retrieved within the top-k unique results."""
    top_k = _dedupe_top_k(retrieved_ids, k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | AbstractSet[str],
    k: int = 5,
) -> float:
    """Fraction of the top-k slots occupied by relevant documents."""
    top_k = _dedupe_top_k(retrieved_ids, k)
    relevant = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def mrr(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | AbstractSet[str],
    k: int | None = None,
) -> float:
    """Mean Reciprocal Rank for a single query (1 / rank of first relevant hit)."""
    top_k = _dedupe_top_k(retrieved_ids, k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | AbstractSet[str] = (),
    k: int = 5,
    relevance_scores: Mapping[str, float] | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain at rank k (binary or graded relevance)."""
    top_k = _dedupe_top_k(retrieved_ids, k)
    gains: dict[str, float] = {doc_id: 1.0 for doc_id in relevant_ids}
    if relevance_scores is not None:
        for doc_id, score in relevance_scores.items():
            if score < 0.0:
                raise ValueError(f"Relevance score for '{doc_id}' must be >= 0, got {score}.")
            gains[doc_id] = float(score)

    positive_gains = [score for score in gains.values() if score > 0.0]
    if not positive_gains:
        return 0.0

    dcg = sum(
        gains.get(doc_id, 0.0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(top_k, start=1)
    )
    ideal = sorted(positive_gains, reverse=True)[:k]
    idcg = sum(score / math.log2(rank + 1) for rank, score in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def average_precision(relevance: Sequence[bool]) -> float:
    """Average precision over a ranked list of binary relevance labels.

    Sums precision@i at every relevant position i and divides by the number of
    relevant items, rewarding rankings that place relevant items first. Returns
    0.0 when no item is relevant.
    """
    hits = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / hits if hits else 0.0
