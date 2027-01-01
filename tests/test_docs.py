"""Keep the documentation honest: code parses, the quickstarts run, links resolve."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
REPO_URL = "https://github.com/buhozurdo/rag-evaluation-framework/blob/main/"


def _blocks(page: Path, language: str) -> list[str]:
    text = page.read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_code_blocks_parse(page: Path) -> None:
    for block in _blocks(page, "python"):
        compile(block, page.name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    for block in _blocks(page, "toml"):
        tomllib.loads(block)


@pytest.mark.parametrize("page", ["README.md", "docs/quickstart.md"])
def test_first_python_block_runs(page: str) -> None:
    exec(compile(_blocks(ROOT / page, "python")[0], page, "exec"), {})


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_links_to_repository_files_exist(page: Path) -> None:
    for target in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text(encoding="utf-8")):
        if target.startswith(REPO_URL):
            assert (ROOT / target.removeprefix(REPO_URL)).exists(), target
        elif not target.startswith("http"):
            assert page.name != "README.md" or page.parent != ROOT, (
                f"PyPI cannot resolve the relative link '{target}'"
            )
            assert (page.parent / target).exists(), target
