"""Tests for deterministic retrieval metrics."""

from __future__ import annotations

import math

import pytest

from rag_evaluation.metrics.retrieval import (
    average_precision,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_and_precision_at_k_deduplicate_retrieved_ids() -> None:
    retrieved = ["d1", "d1", "d2", "d3"]
    relevant = ["d1", "d3", "d4"]

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_retrieval_metrics_handle_empty_relevant_set() -> None:
    assert recall_at_k(["d1", "d2"], [], k=2) == 0.0
    assert precision_at_k(["d1", "d2"], [], k=2) == 0.0
    assert mrr(["d1", "d2"], []) == 0.0
    assert ndcg_at_k(["d1", "d2"], [], k=2) == 0.0


def test_mrr_respects_rank_and_cutoff() -> None:
    assert mrr(["d0", "d1", "d2"], ["d2"]) == pytest.approx(1 / 3)
    assert mrr(["d0", "d1", "d2"], ["d2"], k=2) == 0.0
    assert mrr(["d0", "d1"], ["d9"]) == 0.0


def test_ndcg_at_k_binary_and_graded_relevance() -> None:
    # Ideal order: d2 (gain 2) at rank 1, d1 (gain 1) at rank 2
    # Actual order: d1 at rank 1, d2 at rank 2
    dcg = 1.0 / math.log2(2) + 2.0 / math.log2(3)
    idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
    score = ndcg_at_k(
        ["d1", "d2"],
        k=2,
        relevance_scores={"d1": 1.0, "d2": 2.0},
    )
    assert score == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["d1", "d2"], ["d1", "d2"], k=2) == pytest.approx(1.0)


@pytest.mark.parametrize("k", [0, -1])
def test_retrieval_metrics_reject_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["d1"], ["d1"], k=k)
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["d1"], ["d1"], k=k)
    with pytest.raises(ValueError, match="positive integer"):
        ndcg_at_k(["d1"], ["d1"], k=k)
    with pytest.raises(ValueError, match="positive integer"):
        mrr(["d1"], ["d1"], k=k)


def test_ndcg_rejects_negative_relevance_scores() -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        ndcg_at_k(["d1"], k=1, relevance_scores={"d1": -1.0})


def test_average_precision_rewards_relevant_items_ranked_first() -> None:
    assert average_precision([True, True, False]) == pytest.approx(1.0)
    assert average_precision([False, True, True]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert average_precision([True, False, True]) == pytest.approx((1.0 + 2 / 3) / 2)
    assert average_precision([False, False]) == 0.0
    assert average_precision([]) == 0.0
