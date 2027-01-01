"""The release check stops a tag or changelog that does not match the package version."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

import rag_evaluation

check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "check_release.py"))
DATED = "## [1.2.0] - 2027-03-01\n"


@pytest.mark.parametrize("tag", ["v1.2.0", "1.2.0", None])
def test_a_matching_release_has_no_problems(tag: str | None) -> None:
    assert check["release_problems"]("1.2.0", DATED, tag) == []


@pytest.mark.parametrize(
    ("changelog", "tag", "message"),
    [
        (DATED, "v1.3.0", "The tag is v1.3.0"),
        ("## [1.2.0] - Unreleased\n", "v1.2.0", "needs the line"),
        ("## [1.1.0] - 2027-01-01\n", "v1.2.0", "needs the line"),
    ],
)
def test_a_mismatch_is_reported(changelog: str, tag: str, message: str) -> None:
    (problem,) = check["release_problems"]("1.2.0", changelog, tag)
    assert message in problem


def test_the_version_is_read_from_the_package() -> None:
    assert check["package_version"]() == rag_evaluation.__version__
