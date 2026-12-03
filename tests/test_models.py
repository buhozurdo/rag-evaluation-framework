"""Tests for dataset, response, and report models."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_evaluation.models import (
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    GoldenDataset,
    RAGResponse,
)


def test_golden_dataset_rejects_duplicate_case_ids() -> None:
    with pytest.raises(ValueError, match="Duplicate case id"):
        GoldenDataset(
            name="dup-test",
            cases=[
                DatasetCase(id="c1", query="First query?"),
                DatasetCase(id="c1", query="Second query?"),
            ],
        )


def test_dataset_case_rejects_negative_relevance_score() -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        DatasetCase(id="c1", query="Query?", relevance_scores={"doc-1": -0.5})


def test_golden_dataset_json_and_yaml_round_trip(tmp_path: Path) -> None:
    dataset = GoldenDataset(
        name="faq-golden",
        version="0.1.0",
        description="Core FAQ dataset",
        cases=[
            DatasetCase(
                id="c1",
                query="How do I reset my password?",
                expected_doc_ids=["doc-reset", "doc-auth"],
                relevance_scores={"doc-reset": 2.0, "doc-auth": 1.0},
                reference_answer="Use the Forgot Password link.",
            )
        ],
    )

    json_path = dataset.to_json(tmp_path / "dataset.json")
    loaded_json = GoldenDataset.from_json(json_path)
    assert loaded_json == dataset

    yaml_path = dataset.to_yaml(tmp_path / "dataset.yaml")
    loaded_yaml = GoldenDataset.from_yaml(yaml_path)
    assert loaded_yaml == dataset


def test_evaluation_report_json_round_trip(tmp_path: Path) -> None:
    report = EvaluationReport(
        dataset_name="faq-golden",
        dataset_version="0.1.0",
        run_id="run-001",
        summary={"recall@5": 0.9, "mrr": 0.8},
        cases=[CaseEvaluation(case_id="c1", metrics={"recall@5": 0.9, "mrr": 0.8})],
    )

    out_path = report.to_json(tmp_path / "report.json")
    loaded = EvaluationReport.from_json(out_path)
    assert loaded.dataset_name == report.dataset_name
    assert loaded.run_id == "run-001"
    assert loaded.summary == {"recall@5": 0.9, "mrr": 0.8}


def test_rag_response_validates_non_negative_latency() -> None:
    with pytest.raises(ValueError):
        RAGResponse(case_id="c1", latency_ms=-1.0)
