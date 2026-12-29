"""Tests for dataset, response, and report models."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_evaluation.models import (
    REPORT_SCHEMA_VERSION,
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


def test_evaluation_report_schema_version_round_trips_and_guards(tmp_path: Path) -> None:
    report = EvaluationReport(dataset_name="d", dataset_version="1", run_id="r")
    assert report.schema_version == REPORT_SCHEMA_VERSION == 1
    loaded = EvaluationReport.from_json(report.to_json(tmp_path / "report.json"))
    assert loaded.schema_version == REPORT_SCHEMA_VERSION

    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        '{"dataset_name": "d", "dataset_version": "1", "run_id": "r", "summary": {}}',
        encoding="utf-8",
    )
    assert EvaluationReport.from_json(legacy).schema_version == 1

    future = tmp_path / "future.json"
    future.write_text(
        '{"schema_version": 99, "dataset_name": "d", "dataset_version": "1", "run_id": "r"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="newer than the supported version"):
        EvaluationReport.from_json(future)


def test_golden_dataset_loads_one_case_per_jsonl_line(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    # U+2028 is legal unescaped inside a JSON string and must not split the line.
    path.write_text(
        '{"id": "c1", "query": "¿Cómo\u2028reinicio?", "expected_doc_ids": ["doc-1"]}\n'
        "\n"
        '{"id": "c2", "query": "Second?"}',
        encoding="utf-8",
    )

    dataset = GoldenDataset.from_jsonl(path, name="faq", version="1.2.0", description="FAQ")

    assert dataset == GoldenDataset(
        name="faq",
        version="1.2.0",
        description="FAQ",
        cases=[
            DatasetCase(id="c1", query="¿Cómo\u2028reinicio?", expected_doc_ids=["doc-1"]),
            DatasetCase(id="c2", query="Second?"),
        ],
    )


@pytest.mark.parametrize("bad_line", ["{not json", '{"id": "c2"}', "[]"])
def test_golden_dataset_jsonl_error_names_the_line(tmp_path: Path, bad_line: str) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text(f'{{"id": "c1", "query": "Q?"}}\n\n{bad_line}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"golden\.jsonl, line 3: "):
        GoldenDataset.from_jsonl(path, name="faq", version="1.0.0")


def test_golden_dataset_jsonl_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text('{"id": "c1", "query": "Q?"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case id 'c1'"):
        GoldenDataset.from_jsonl(path, name="faq", version="1.0.0")
