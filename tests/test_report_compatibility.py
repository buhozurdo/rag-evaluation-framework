"""Which saved reports can be read, and which pairs of reports can be compared."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_evaluation import (
    REPORT_SCHEMA_VERSION,
    CaseEvaluation,
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    QualityGate,
    RAGResponse,
    evaluate_gates,
)
from rag_evaluation.metrics.generation import JUDGE_PROMPT_VERSION

DATA = Path(__file__).parent / "data"
GATE = QualityGate(metric="recall@5", max_regression=0.05)


def _report(*case_ids: str, **fields: Any) -> EvaluationReport:
    values: dict[str, Any] = {
        "dataset_name": "product-docs",
        "dataset_version": "1.0.0",
        "run_id": "now",
        "summary": {"recall@5": 0.9},
        "cases": [CaseEvaluation(case_id=case_id) for case_id in case_ids],
    }
    return EvaluationReport(**(values | fields))


@pytest.mark.parametrize("name", ["report-0.2.2.json", "report-0.4.0.json"])
def test_baselines_from_earlier_releases_still_work(name: str) -> None:
    baseline = EvaluationReport.from_json(DATA / name)
    assert baseline.schema_version == 1
    assert baseline.failed_case_ids == []
    result = evaluate_gates(_report("c1"), [GATE], baseline=baseline)
    assert result.passed
    assert result.warnings == []


def test_reports_from_a_newer_format_are_rejected(tmp_path: Path) -> None:
    data = json.loads((DATA / "report-0.4.0.json").read_text(encoding="utf-8"))
    path = tmp_path / "future.json"
    path.write_text(json.dumps(data | {"schema_version": REPORT_SCHEMA_VERSION + 1}))
    with pytest.raises(ValueError, match="Upgrade rag-evaluation-framework"):
        EvaluationReport.from_json(path)


def test_unknown_fields_from_a_newer_release_are_ignored(tmp_path: Path) -> None:
    data = json.loads((DATA / "report-0.4.0.json").read_text(encoding="utf-8"))
    path = tmp_path / "newer.json"
    path.write_text(json.dumps(data | {"added_later": 1}))
    assert EvaluationReport.from_json(path).summary["recall@5"] == 0.9


def test_different_cases_under_one_version_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"different cases \(c2, c3\).*Change the dataset version"):
        evaluate_gates(_report("c1", "c2"), [GATE], baseline=_report("c1", "c3"))


def test_reports_with_only_averages_can_be_compared() -> None:
    assert evaluate_gates(_report("c1"), [GATE], baseline=_report()).passed


@pytest.mark.parametrize("missing_from", ["current", "baseline"])
def test_a_missing_metric_fails_the_gate(missing_from: str) -> None:
    reports = {"current": _report("c1"), "baseline": _report("c1")}
    reports[missing_from].summary.clear()
    result = evaluate_gates(reports["current"], [GATE], baseline=reports["baseline"])
    assert not result.passed
    assert f"missing from {missing_from}" in result.summary_text()


def test_judge_and_baseline_problems_are_warnings() -> None:
    baseline = _report(metadata={"judge_model": "old", "judge_prompt_version": 1})
    baseline.cases = [CaseEvaluation(case_id="c1", error="boom")]
    current = _report("c1", metadata={"judge_model": "new", "judge_prompt_version": 2})
    result = evaluate_gates(current, [GATE], baseline=baseline)
    assert result.passed
    text = result.summary_text()
    assert "[WARN] The judge model changed since the baseline (old -> new)" in text
    assert "[WARN] The judge prompts changed since the baseline (1 -> 2)" in text
    assert "[WARN] The baseline averages leave out 1 cases that failed: c1" in text


class RecordingJudge:
    """Has a model name, and keeps the prompts it receives."""

    model = "recorder-1"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return '{"score": 1.0, "verdicts": [1], "reason": "ok"}'


def _run(judge: Any) -> EvaluationReport:
    dataset = GoldenDataset(
        name="d", cases=[DatasetCase(id="a", query="query", reference_answer="reference")]
    )
    response = RAGResponse(case_id="a", contexts=["context"], answer="answer")
    return Evaluator(judge=judge).evaluate(dataset, [response])


def test_reports_identify_the_judge() -> None:
    metadata = _run(RecordingJudge()).metadata
    assert metadata["judge_model"] == "recorder-1"
    assert metadata["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    unnamed = SimpleNamespace(complete=RecordingJudge().complete)
    assert "judge_model" not in _run(unnamed).metadata


def test_changing_a_prompt_requires_a_new_prompt_version() -> None:
    judge = RecordingJudge()
    _run(judge)
    digest = hashlib.sha256("\0".join(judge.prompts).encode()).hexdigest()[:16]
    # If this fails, raise JUDGE_PROMPT_VERSION, add the new pair here, and tell users in
    # the changelog to rebuild their baselines.
    assert (JUDGE_PROMPT_VERSION, digest) == (1, "cb2cb361bae3ada6")
