"""Agreement between judge scores and human labels."""

from __future__ import annotations

from typing import Any

import pytest

from rag_evaluation import CaseEvaluation, EvaluationReport, judge_agreement


def _report(**scores: float) -> EvaluationReport:
    cases = [CaseEvaluation(case_id=c, metrics={"faithfulness": s}) for c, s in scores.items()]
    cases.append(CaseEvaluation(case_id="unscored"))
    return EvaluationReport(dataset_name="d", dataset_version="1", run_id="r", cases=cases)


def test_measures_agreement_errors_and_bias() -> None:
    report = _report(a=0.9, b=0.8, c=0.2, d=0.4, extra=1.0)
    result = judge_agreement(report, "faithfulness", {"a": 1, "b": 0, "c": 0, "d": 1})
    assert result.cases == 4
    assert result.agreement == 0.5
    assert result.kappa == pytest.approx(0.0)
    assert result.false_passes == ["b"]
    assert result.false_failures == ["d"]
    assert result.mean_absolute_error == pytest.approx((0.1 + 0.8 + 0.2 + 0.6) / 4)
    assert result.bias == pytest.approx((-0.1 + 0.8 + 0.2 - 0.6) / 4)


def test_kappa_matches_a_worked_example() -> None:
    # 20 both pass, 5 judge only, 10 human only, 15 both fail: the textbook value is 0.4.
    groups = [(20, 1.0, 1), (5, 1.0, 0), (10, 0.0, 1), (15, 0.0, 0)]
    scores: dict[str, float] = {}
    labels: dict[str, float] = {}
    for group, (size, score, label) in enumerate(groups):
        for i in range(size):
            scores[f"c{group}_{i}"], labels[f"c{group}_{i}"] = score, label
    result = judge_agreement(_report(**scores), "faithfulness", labels)
    assert result.agreement == pytest.approx(0.7)
    assert result.kappa == pytest.approx(0.4)


def test_threshold_is_inclusive_and_configurable() -> None:
    report = _report(a=0.8)
    assert judge_agreement(report, "faithfulness", {"a": 0.8}, threshold=0.8).agreement == 1.0
    strict = judge_agreement(report, "faithfulness", {"a": 1}, threshold=0.9)
    assert strict.false_failures == ["a"]


def test_kappa_is_undefined_when_every_verdict_is_the_same() -> None:
    result = judge_agreement(_report(a=0.9, b=1.0), "faithfulness", {"a": 1, "b": 1})
    assert result.agreement == 1.0
    assert result.kappa is None


@pytest.mark.parametrize(
    ("labels", "options", "match"),
    [
        ({}, {}, "at least one label"),
        ({"a": 1, "nope": 1, "unscored": 0}, {}, "labelled cases: nope, unscored"),
        ({"a": 2}, {}, "Label 'a' must be a number from 0 to 1"),
        ({"a": True}, {}, "Label 'a' must be a number from 0 to 1"),
        ({"a": 1}, {"threshold": float("nan")}, "threshold must be a number from 0 to 1"),
    ],
)
def test_invalid_input(labels: dict[str, Any], options: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        judge_agreement(_report(a=0.9), "faithfulness", labels, **options)
