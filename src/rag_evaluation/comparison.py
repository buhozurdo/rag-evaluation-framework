"""Side-by-side comparison of several runs on the same dataset."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, Field

from rag_evaluation._markdown import table
from rag_evaluation.gates import require_comparable, require_finite_scores
from rag_evaluation.models import EvaluationReport

_STATISTICS = ("p50_latency_ms", "p95_latency_ms", "judge_input_tokens", "judge_output_tokens")


class RunComparison(BaseModel):
    """Scores of several runs. ``labels`` keeps their order; the first is the reference.

    ``metrics`` maps each metric to its average in every run, and ``statistics`` does the
    same for latency and judge tokens. A run without a value has ``None``.
    ``failed_cases`` counts the cases each run could not evaluate.
    """

    labels: list[str]
    metrics: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    statistics: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    failed_cases: dict[str, int] = Field(default_factory=dict)

    def to_markdown(self) -> str:
        """Render a table with each run's score and its difference from the first run."""
        rows = [self._row(name, values, 4) for name, values in self.metrics.items()]
        rows += [self._row(name, values, 0) for name, values in self.statistics.items()]
        if any(self.failed_cases.values()):
            rows.append(["failed cases", *(str(self.failed_cases[name]) for name in self.labels)])
        return table(["Metric", *self.labels], rows, text_columns=1)

    def _row(self, name: str, values: Mapping[str, float | None], digits: int) -> list[str]:
        reference = values[self.labels[0]]
        row = [name]
        for label in self.labels:
            value = values[label]
            if value is None:
                row.append("n/a")
            elif label == self.labels[0] or reference is None:
                row.append(f"{value:.{digits}f}")
            else:
                row.append(f"{value:.{digits}f} ({value - reference:+.{digits}f})")
        return row


def compare_reports(reports: Mapping[str, EvaluationReport]) -> RunComparison:
    """Compare two or more runs, given as ``{label: report}``, with the first as reference.

    Raises ``ValueError`` if the runs used another dataset, dataset version or set of
    cases, or if a score is NaN or infinite.
    """
    if len(reports) < 2:
        raise ValueError("Comparing runs needs at least two reports.")
    labels = list(reports)
    reference = reports[labels[0]]
    for label, report in reports.items():
        require_finite_scores(report, label)
        require_comparable(report, reference)

    names = dict.fromkeys(name for report in reports.values() for name in report.summary)
    statistics = {
        name: {label: _number(report.metadata.get(name)) for label, report in reports.items()}
        for name in _STATISTICS
    }
    return RunComparison(
        labels=labels,
        metrics={
            name: {label: report.summary.get(name) for label, report in reports.items()}
            for name in names
        },
        statistics={
            name: values
            for name, values in statistics.items()
            if any(value is not None for value in values.values())
        },
        failed_cases={label: len(report.failed_case_ids) for label, report in reports.items()},
    )


def _number(value: object) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None
