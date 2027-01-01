"""``rag-regress``: check and compare saved reports, from CI or a terminal."""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from rag_evaluation.comparison import compare_reports
from rag_evaluation.gates import QualityGate, evaluate_gates
from rag_evaluation.models import EvaluationReport

EXIT_PASSED = 0
EXIT_GATE_FAILED = 1
EXIT_USAGE_ERROR = 2


class _UsageError(Exception):
    """The inputs cannot be checked, which is different from a failed gate."""


class _GateSettings(BaseModel):
    """One entry of the ``[gates]`` table. A misspelled setting must not be ignored."""

    model_config = ConfigDict(extra="forbid", strict=True)

    min_score: float | None = None
    max_regression: float | None = None


class _GatesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gates: dict[str, _GateSettings]


def _describe(exc: Exception) -> str:
    """Put an error on one line, without pydantic's type codes and links."""
    if not isinstance(exc, ValidationError):
        return str(exc)
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"])
        parts.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "; ".join(parts)


def _load_report(path: Path) -> EvaluationReport:
    try:
        return EvaluationReport.from_json(path)
    except (OSError, ValueError) as exc:
        raise _UsageError(f"cannot read report '{path}': {_describe(exc)}") from exc


def _load_gates(path: Path) -> list[QualityGate]:
    try:
        parsed = _GatesFile.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        if not parsed.gates:
            raise ValueError("the [gates] table defines no gates")
        return [
            QualityGate(
                metric=metric,
                min_score=settings.min_score,
                max_regression=settings.max_regression,
            )
            for metric, settings in parsed.gates.items()
        ]
    except (OSError, ValueError, RecursionError) as exc:  # tomllib recurses on nested values
        raise _UsageError(f"cannot read gates '{path}': {_describe(exc)}") from exc


def _check(
    report_path: Path,
    gates_path: Path,
    baseline_path: Path | None,
    max_failed_cases: int,
    output: str,
) -> int:
    report = _load_report(report_path)
    baseline = _load_report(baseline_path) if baseline_path is not None else None
    gates = _load_gates(gates_path)
    try:
        result = evaluate_gates(
            report, gates, baseline=baseline, max_failed_cases=max_failed_cases
        )
    except ValueError as exc:
        raise _UsageError(str(exc)) from exc
    if output == "text":
        print(result.summary_text())
    elif output == "markdown":
        print(result.to_markdown())
    else:
        print(result.model_dump_json(indent=2))
    return EXIT_PASSED if result.passed else EXIT_GATE_FAILED


def _compare(paths: Sequence[Path], output: str) -> int:
    stems = [path.stem for path in paths]
    labels = stems if len(set(stems)) == len(stems) else [path.as_posix() for path in paths]
    if len(set(labels)) != len(labels):
        raise _UsageError("the same report was given twice")
    reports = {label: _load_report(path) for label, path in zip(labels, paths, strict=True)}
    try:
        comparison = compare_reports(reports)
    except ValueError as exc:
        raise _UsageError(str(exc)) from exc
    if output == "markdown":
        print(comparison.to_markdown())
    else:
        print(comparison.model_dump_json(indent=2))
    return EXIT_PASSED


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-regress", description="Regression gates for saved RAG evaluation reports."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check",
        help="check a saved report against quality gates",
        description="Check a saved report against quality gates. Does not run your RAG system.",
        epilog="Exit codes: 0 every gate passed, 1 a gate failed, 2 usage error.",
    )
    check.add_argument("report", type=Path, help="report saved with EvaluationReport.to_json()")
    check.add_argument("--gates", type=Path, required=True, help="TOML file with a [gates] table")
    check.add_argument(
        "--baseline", type=Path, help="baseline report, needed by gates with max_regression"
    )
    check.add_argument(
        "--max-failed-cases",
        type=int,
        default=0,
        metavar="N",
        help="cases that may have failed to evaluate (default: 0)",
    )
    check.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="output format (default: text)",
    )
    compare = commands.add_parser(
        "compare",
        help="compare runs of the same dataset side by side",
        description="Compare saved reports of the same dataset. The first is the reference.",
        epilog="Exit codes: 0 compared, 2 usage error.",
    )
    compare.add_argument("reports", type=Path, nargs="+", metavar="REPORT")
    compare.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="output format (default: markdown)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "compare":
            return _compare(args.reports, args.format)
        return _check(
            args.report, args.gates, args.baseline, args.max_failed_cases, args.format
        )
    except _UsageError as exc:
        print(f"rag-regress: error: {exc}", file=sys.stderr)
        return EXIT_USAGE_ERROR
