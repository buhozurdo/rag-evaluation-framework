"""Regression testing and CI/CD quality gates."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, Field, model_validator

from rag_evaluation._markdown import table
from rag_evaluation._validation import UnitNumber, whole_number
from rag_evaluation.models import EvaluationReport

_TOLERANCE = 1e-9
"""Slack for floating-point noise, so 0.90 -> 0.85 counts as a drop of exactly 0.05."""


class QualityGate(BaseModel):
    """Threshold and regression policy for a single evaluation metric."""

    metric: str = Field(min_length=1)
    min_score: UnitNumber | None = None
    max_regression: UnitNumber | None = None

    @model_validator(mode="after")
    def _require_at_least_one_check(self) -> QualityGate:
        if self.min_score is None and self.max_regression is None:
            raise ValueError(
                f"QualityGate for '{self.metric}' must define min_score or max_regression."
            )
        return self


class GateResult(BaseModel):
    """Evaluation outcome for a single quality gate."""

    metric: str
    passed: bool
    current_score: float | None = None
    baseline_score: float | None = None
    delta: float | None = None
    reasons: list[str] = Field(default_factory=list)


class RegressionReport(BaseModel):
    """Aggregated quality gate and baseline comparison report.

    ``errors`` lists problems with the whole run, such as too many failed cases. Any
    error makes ``passed`` false even if every gate passed. ``warnings`` lists differences
    that can explain a change in scores, such as another judge model; they do not affect
    ``passed``.
    """

    passed: bool
    gates: list[GateResult] = Field(default_factory=list)
    deltas: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def summary_text(self) -> str:
        """Render a concise human-readable report suitable for CI logs."""
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"Quality Gates: {status}", *(f"  [FAIL] {error}" for error in self.errors)]
        for gate in self.gates:
            tag = "PASS" if gate.passed else "FAIL"
            score_str = f"{gate.current_score:.4f}" if gate.current_score is not None else "missing"
            if gate.delta is not None:
                line = f"  [{tag}] {gate.metric}: {score_str} (delta {gate.delta:+.4f})"
            else:
                line = f"  [{tag}] {gate.metric}: {score_str}"
            if gate.reasons:
                line += f" -> {'; '.join(gate.reasons)}"
            lines.append(line)
        lines.extend(f"  [WARN] {warning}" for warning in self.warnings)
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Render the result as Markdown, for example for a GitHub Actions job summary."""
        rows = [
            [
                "pass" if gate.passed else "**FAIL**",
                gate.metric,
                "; ".join(gate.reasons),
                "missing" if gate.current_score is None else f"{gate.current_score:.4f}",
                "" if gate.baseline_score is None else f"{gate.baseline_score:.4f}",
                "" if gate.delta is None else f"{gate.delta:+.4f}",
            ]
            for gate in self.gates
        ]
        header = ["Result", "Metric", "Reason", "Score", "Baseline", "Change"]
        parts = [f"### Quality gates: {'passed' if self.passed else 'failed'}"]
        parts += [f"**Error:** {error}" for error in self.errors]
        parts.append(table(header, rows, text_columns=3))
        parts += [f"**Warning:** {warning}" for warning in self.warnings]
        return "\n\n".join(parts)


def require_comparable(current: EvaluationReport, baseline: EvaluationReport) -> None:
    """Raise ``ValueError`` if the reports come from another dataset, version or cases."""
    if (current.dataset_name, current.dataset_version) != (
        baseline.dataset_name,
        baseline.dataset_version,
    ):
        raise ValueError(
            f"Baseline was built from dataset '{baseline.dataset_name}' version "
            f"'{baseline.dataset_version}', but the current report uses "
            f"'{current.dataset_name}' version '{current.dataset_version}'. "
            "Rebuild the baseline with the current dataset."
        )
    current_ids = {case.case_id for case in current.cases}
    baseline_ids = {case.case_id for case in baseline.cases}
    # A report without cases only carries averages, so there is nothing to check.
    if current_ids and baseline_ids and current_ids != baseline_ids:
        changed = ", ".join(sorted(current_ids ^ baseline_ids))
        raise ValueError(
            f"The baseline and the current report have different cases ({changed}), although "
            f"both use dataset '{current.dataset_name}' version '{current.dataset_version}'. "
            "Change the dataset version and rebuild the baseline."
        )


def _comparison_warnings(current: EvaluationReport, baseline: EvaluationReport) -> list[str]:
    """Differences between two comparable reports that can move the scores."""
    warnings = []
    for key, label in (("judge_model", "judge model"), ("judge_prompt_version", "judge prompts")):
        before, now = baseline.metadata.get(key), current.metadata.get(key)
        if before is not None and now is not None and before != now:
            warnings.append(
                f"The {label} changed since the baseline ({before} -> {now}), which can move "
                "the judge scores."
            )
    failed = baseline.failed_case_ids
    if failed:
        warnings.append(
            f"The baseline averages leave out {len(failed)} cases that failed: {', '.join(failed)}."
        )
    return warnings


def require_finite_scores(report: EvaluationReport, label: str) -> None:
    """Every comparison with NaN is false, so a gate would pass without a valid score."""
    for metric, score in report.summary.items():
        if not math.isfinite(score):
            raise ValueError(f"Score for '{metric}' in the {label} report is not a finite number.")


def evaluate_gates(
    current: EvaluationReport,
    gates: Sequence[QualityGate],
    baseline: EvaluationReport | None = None,
    *,
    max_failed_cases: int = 0,
) -> RegressionReport:
    """Validate ``current`` against configured quality gates and optional ``baseline``.

    Raises ``ValueError`` if ``baseline`` was built from another dataset, dataset version
    or set of cases, because the two sets of scores are not comparable, or if a summary
    score in either report is NaN or infinite.

    Averages leave out the cases that failed in a ``continue_on_error`` run, so the
    result does not pass when ``current`` has more than ``max_failed_cases`` of them.
    """
    max_failed_cases = whole_number(max_failed_cases, "max_failed_cases", minimum=0)
    deltas: dict[str, float] = {}
    require_finite_scores(current, "current")
    if baseline is not None:
        require_finite_scores(baseline, "baseline")
        require_comparable(current, baseline)
        for metric, curr_val in current.summary.items():
            if metric in baseline.summary:
                deltas[metric] = curr_val - baseline.summary[metric]

    results: list[GateResult] = []
    for gate in gates:
        reasons: list[str] = []
        current_score = current.summary.get(gate.metric)
        baseline_score = baseline.summary.get(gate.metric) if baseline is not None else None
        delta = (
            current_score - baseline_score
            if current_score is not None and baseline_score is not None
            else None
        )

        if current_score is None:
            reasons.append(f"Metric '{gate.metric}' missing from current evaluation summary.")
        else:
            if gate.min_score is not None and current_score < gate.min_score - _TOLERANCE:
                reasons.append(
                    f"Score {current_score:.4f} is below minimum threshold {gate.min_score:.4f}."
                )
            if gate.max_regression is not None:
                if baseline is None:
                    reasons.append(
                        f"Baseline report required to check max_regression for '{gate.metric}'."
                    )
                elif baseline_score is None:
                    reasons.append(
                        f"Metric '{gate.metric}' missing from baseline evaluation summary."
                    )
                elif delta is not None and delta < -gate.max_regression - _TOLERANCE:
                    reasons.append(
                        f"Regression {delta:+.4f} exceeds allowed drop -{gate.max_regression:.4f}."
                    )

        results.append(
            GateResult(
                metric=gate.metric,
                passed=not reasons,
                current_score=current_score,
                baseline_score=baseline_score,
                delta=delta,
                reasons=reasons,
            )
        )

    errors: list[str] = []
    failed = current.failed_case_ids
    if len(failed) > max_failed_cases:
        errors.append(
            f"{len(failed)} of {len(current.cases)} cases could not be evaluated "
            f"(allowed: {max_failed_cases}): {', '.join(failed)}"
        )

    return RegressionReport(
        passed=not errors and all(result.passed for result in results),
        gates=results,
        deltas=deltas,
        errors=errors,
        warnings=_comparison_warnings(current, baseline) if baseline is not None else [],
    )
