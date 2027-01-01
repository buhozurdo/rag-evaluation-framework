"""Check that this commit is ready to publish: ``python scripts/check_release.py [TAG]``.

The tag must match ``rag_evaluation.__version__``, and CHANGELOG.md must have a dated section
for that version.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def release_problems(version: str, changelog: str, tag: str | None = None) -> list[str]:
    problems = []
    if tag is not None and tag.removeprefix("v") != version:
        problems.append(
            f"The tag is {tag} but the package version is {version}. Change __version__ in "
            "src/rag_evaluation/__init__.py, or use another tag."
        )
    if not re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", changelog, re.M):
        problems.append(
            f"CHANGELOG.md needs the line '## [{version}] - YYYY-MM-DD' with the release date."
        )
    return problems


def package_version() -> str:
    source = (ROOT / "src" / "rag_evaluation" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "(.+)"$', source, re.M)
    assert match, "__version__ not found"
    return match[1]


def main(arguments: list[str]) -> int:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    problems = release_problems(package_version(), changelog, *arguments[:1])
    for problem in problems:
        print(f"::error::{problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
