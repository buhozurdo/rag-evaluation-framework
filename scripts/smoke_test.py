"""Check an installed package with no extras: examples, type marker and command line.

Run it with the Python of a clean environment where only the built package is installed.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import rag_evaluation
from rag_evaluation import EvaluationReport

ROOT = Path(__file__).resolve().parents[1]
COMMAND = Path(sys.executable).with_name(
    "rag-regress.exe" if sys.platform == "win32" else "rag-regress"
)


def main() -> None:
    location = Path(rag_evaluation.__file__).resolve()
    assert ROOT / "src" not in location.parents, f"this is the source tree: {location}"
    assert files("rag_evaluation").joinpath("py.typed").is_file()
    assert version("rag-evaluation-framework") == rag_evaluation.__version__

    with tempfile.TemporaryDirectory() as folder:
        for example in ("quickstart.py", "custom_metrics.py"):
            subprocess.run([sys.executable, ROOT / "examples" / example], cwd=folder, check=True)

        report = Path(folder, "report.json")
        EvaluationReport(
            dataset_name="smoke", dataset_version="1", run_id="r", summary={"mrr": 0.9}
        ).to_json(report)
        gates = Path(folder, "gates.toml")
        for minimum, expected in ((0.5, 0), (0.95, 1)):
            gates.write_text(f"[gates]\nmrr = {{ min_score = {minimum} }}\n", encoding="utf-8")
            code = subprocess.run([COMMAND, "check", report, "--gates", gates]).returncode
            assert code == expected, f"rag-regress returned {code}, expected {expected}"

    print(f"rag-evaluation-framework {rag_evaluation.__version__} works as installed.")


if __name__ == "__main__":
    main()
