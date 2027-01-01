"""Run comparison and the Markdown and JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_evaluation import (
    CaseEvaluation,
    EvaluationReport,
    QualityGate,
    compare_reports,
    evaluate_gates,
)
from rag_evaluation.cli import main


def _report(summary: dict[str, float], version: str = "1", **fields: Any) -> EvaluationReport:
    return EvaluationReport(
        dataset_name="d", dataset_version=version, run_id="r", summary=summary, **fields
    )


SMALL = _report({"recall@5": 0.8, "mrr": 0.5}, metadata={"p95_latency_ms": 410.0})
LARGE = _report({"recall@5": 0.9, "faithfulness": 0.7}, metadata={"p95_latency_ms": 530.4})


def test_markdown_shows_differences_from_the_first_run() -> None:
    assert compare_reports({"small": SMALL, "large": LARGE}).to_markdown().splitlines() == [
        "| Metric | small | large |",
        "| --- | ---: | ---: |",
        "| recall@5 | 0.8000 | 0.9000 (+0.1000) |",
        "| mrr | 0.5000 | n/a |",
        "| faithfulness | n/a | 0.7000 |",
        "| p95_latency_ms | 410 | 530 (+120) |",
    ]


def test_failed_cases_are_shown() -> None:
    broken = _report({"mrr": 1.0}, cases=[CaseEvaluation(case_id="a", error="boom")])
    clean = _report({"mrr": 1.0}, cases=[CaseEvaluation(case_id="a")])
    comparison = compare_reports({"clean": clean, "broken": broken})
    assert comparison.failed_cases == {"clean": 0, "broken": 1}
    assert "| failed cases | 0 | 1 |" in comparison.to_markdown()


def test_labels_cannot_break_the_table() -> None:
    header = compare_reports({"a|b": SMALL, "c\nd": LARGE}).to_markdown().splitlines()[0]
    assert header == r"| Metric | a\|b | c d |"


def test_runs_must_be_comparable() -> None:
    with pytest.raises(ValueError, match="at least two"):
        compare_reports({"only": SMALL})
    with pytest.raises(ValueError, match="version '2'"):
        compare_reports({"a": SMALL, "b": _report({"mrr": 1.0}, version="2")})


def test_gate_result_as_markdown() -> None:
    current = _report({"mrr": 0.5}, cases=[CaseEvaluation(case_id="a", error="boom")])
    baseline = _report({"mrr": 0.9}, cases=[CaseEvaluation(case_id="a", error="boom")])
    gates = [
        QualityGate(metric="mrr", min_score=0.4, max_regression=0.1),
        QualityGate(metric="gone", min_score=0.1),
    ]
    text = evaluate_gates(current, gates, baseline=baseline).to_markdown()
    assert text.startswith("### Quality gates: failed\n\n**Error:** 1 of 1 cases")
    assert "| **FAIL** | mrr | Regression -0.4000 exceeds" in text
    assert "| 0.5000 | 0.9000 | -0.4000 |" in text
    assert "| missing |  |  |" in text
    assert "**Warning:** The baseline averages" in text

    passed = evaluate_gates(_report({"mrr": 0.5}), gates[:1], baseline=_report({"mrr": 0.5}))
    assert passed.to_markdown().startswith("### Quality gates: passed")
    assert "| pass | mrr |  | 0.5000 | 0.5000 | +0.0000 |" in passed.to_markdown()


def test_cli_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    small = str(SMALL.to_json(tmp_path / "small.json"))
    large = str(LARGE.to_json(tmp_path / "large.json"))
    assert main(["compare", small, large]) == 0
    assert "| Metric | small | large |" in capsys.readouterr().out
    assert main(["compare", small, large, "--format", "json"]) == 0
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["recall@5"] == {"small": 0.8, "large": 0.9}

    (tmp_path / "other").mkdir()
    same_name = str(LARGE.to_json(tmp_path / "other" / "small.json"))
    assert main(["compare", small, same_name]) == 0
    assert "other/small.json" in capsys.readouterr().out


def test_cli_compare_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    small = str(SMALL.to_json(tmp_path / "small.json"))
    assert main(["compare", small]) == 2
    assert "at least two" in capsys.readouterr().err
    assert main(["compare", small, small]) == 2
    assert "given twice" in capsys.readouterr().err


@pytest.mark.parametrize(("output", "start"), [("markdown", "### Quality"), ("json", "{")])
def test_cli_check_formats(
    output: str, start: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = str(SMALL.to_json(tmp_path / "small.json"))
    gates = tmp_path / "gates.toml"
    gates.write_text("[gates]\nmrr = { min_score = 0.9 }\n", encoding="utf-8")
    assert main(["check", report, "--gates", str(gates), "--format", output]) == 1
    assert capsys.readouterr().out.startswith(start)
