"""Guard against the package version drifting between its two declarations."""

from __future__ import annotations

import tomllib
from pathlib import Path

import rag_evaluation

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_dunder_version_matches_pyproject() -> None:
    with PYPROJECT.open("rb") as fh:
        project_version = tomllib.load(fh)["project"]["version"]
    assert rag_evaluation.__version__ == project_version
