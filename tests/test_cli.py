"""Tests for the ``rag-regress`` command."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from rag_evaluation.cli import main
from rag_evaluation.models import EvaluationReport

GATES = """
[gates]
"recall@5" = { min_score = 0.80, max_regression = 0.02 }
mrr = { max_regression = 0.05 }
"""


def _save_report(path: Path, *, recall: float, mrr: float = 0.9, version: str = "1.0.0") -> str:
    report = EvaluationReport(
        dataset_name="docs",
        dataset_version=version,
        run_id="r",
        summary={"recall@5": recall, "mrr": mrr},
    )
    return str(report.to_json(path))


def _save_gates(tmp_path: Path, text: str = GATES) -> str:
    path = tmp_path / "gates.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_exit_0_and_summary_when_every_gate_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90, mrr=0.85)
    baseline = _save_report(tmp_path / "baseline.json", recall=0.90)

    code = main(["check", report, "--baseline", baseline, "--gates", _save_gates(tmp_path)])

    out, err = capsys.readouterr()
    assert code == 0
    assert out.splitlines()[0] == "Quality Gates: PASSED"
    assert "[PASS] mrr: 0.8500 (delta -0.0500)" in out
    assert err == ""


def test_exit_1_when_a_gate_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.85)
    baseline = _save_report(tmp_path / "baseline.json", recall=0.90)

    code = main(["check", report, "--baseline", baseline, "--gates", _save_gates(tmp_path)])

    out = capsys.readouterr().out
    assert code == 1
    assert "[FAIL] recall@5" in out
    assert "[PASS] mrr" in out


def test_baseline_is_optional_for_min_score_gates(tmp_path: Path) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90)
    gates = _save_gates(tmp_path, "[gates]\nmrr = { min_score = 0.8 }\n")
    assert main(["check", report, "--gates", gates]) == 0


def test_max_regression_gate_fails_without_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90)
    assert main(["check", report, "--gates", _save_gates(tmp_path)]) == 1
    assert "Baseline report required" in capsys.readouterr().out


def test_exit_2_when_baseline_is_from_another_dataset_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90, version="2.0.0")
    baseline = _save_report(tmp_path / "baseline.json", recall=0.90)

    code = main(["check", report, "--baseline", baseline, "--gates", _save_gates(tmp_path)])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "Baseline was built from dataset" in err


@pytest.mark.parametrize("broken", ["report.json", "baseline.json", "gates.toml"])
@pytest.mark.parametrize("content", [None, b"not valid", b"\xff\xfe"])
def test_exit_2_names_the_missing_or_invalid_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], broken: str, content: bytes | None
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90)
    baseline = _save_report(tmp_path / "baseline.json", recall=0.90)
    gates = _save_gates(tmp_path)
    if content is None:
        (tmp_path / broken).unlink()
    else:
        (tmp_path / broken).write_bytes(content)

    assert main(["check", report, "--baseline", baseline, "--gates", gates]) == 2

    err = capsys.readouterr().err
    assert err.startswith("rag-regress: error: ")
    assert broken in err


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "gates"),
        ("[gates]\n", "no gates"),
        ("gates = 3\n", "gates"),
        ("[gates]\nmrr = 0.8\n", "mrr"),
        ("[gates]\nmrr = {}\n", "must define min_score or max_regression"),
        ("[gates]\nmrr = { min_score = 0.8, max_regresion = 0.1 }\n", "max_regresion"),
        ("[gates]\nmrr = { min_score = 0.8, metric = 'x' }\n", "metric"),
        ("[gates]\nmrr = { min_score = 80 }\n", "min_score"),
        ("[gates]\nmrr = { min_score = nan }\n", "min_score"),
        ("[gates]\nmrr = { min_score = true }\n", "min_score"),
        ("[gates]\nmrr = { min_score = 0.8 }\n[gate]\n", "gate"),
    ],
)
def test_exit_2_explains_invalid_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, expected: str
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90)
    assert main(["check", report, "--gates", _save_gates(tmp_path, text)]) == 2
    err = capsys.readouterr().err
    assert "gates.toml" in err
    assert expected in err.partition("gates.toml")[2]


def test_exit_2_when_a_score_is_not_a_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.json"
    report.write_text(
        '{"dataset_name": "docs", "dataset_version": "1", "run_id": "r", "summary": {"mrr": NaN}}',
        encoding="utf-8",
    )
    gates = _save_gates(tmp_path, "[gates]\nmrr = { min_score = 0.8 }\n")
    assert main(["check", str(report), "--gates", gates]) == 2
    assert "summary.mrr: Input should be a finite number" in capsys.readouterr().err


def test_exit_2_when_gates_file_is_nested_too_deeply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _save_report(tmp_path / "report.json", recall=0.90)
    gates = _save_gates(tmp_path, f"gates = {'[' * 5000}{']' * 5000}\n")
    assert main(["check", report, "--gates", gates]) == 2
    assert "gates.toml" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["check"], ["check", "report.json"]])
def test_exit_2_on_missing_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_package_installs_the_rag_regress_command() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts == {"rag-regress": "rag_evaluation.cli:main"}
