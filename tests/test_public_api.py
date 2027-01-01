"""The public API is a contract. ``data/public_api.json`` records it.

If a test here fails, you changed the API. Additions are fine in a minor release; removals,
renames and new required parameters need a major one (see docs/api.md). Record the change
with ``python tests/test_public_api.py``, and review the diff of the JSON file.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import BaseModel

import rag_evaluation
import rag_evaluation.metrics

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).parent / "data" / "public_api.json"
MODULES = (rag_evaluation, rag_evaluation.metrics)


def _parameters(function: Any) -> list[str]:
    """Names in order, with ``=`` if optional and a leading ``*`` if keyword-only."""
    described = []
    for name, parameter in inspect.signature(function).parameters.items():
        if name == "self":
            continue
        keyword_only = parameter.kind is parameter.KEYWORD_ONLY
        optional = parameter.default is not parameter.empty
        described.append(f"{'*' if keyword_only else ''}{name}{'=' if optional else ''}")
    return described


def _describe(value: Any) -> Any:
    if not inspect.isclass(value):
        return _parameters(value) if callable(value) else type(value).__name__
    described: dict[str, Any] = {}
    if issubclass(value, BaseModel):
        described["fields"] = [
            name if field.is_required() else f"{name}="
            for name, field in value.model_fields.items()
        ]
    elif "__init__" in vars(value) and not getattr(value, "_is_protocol", False):
        described["init"] = _parameters(value)
    for name, member in sorted(vars(value).items()):
        if name.startswith("_") or name == "model_config":
            continue
        if isinstance(member, property):
            described[name] = "property"
        elif isinstance(member, classmethod) or inspect.isfunction(member):
            described[name] = _parameters(getattr(value, name))
    return described


def _public_api() -> dict[str, Any]:
    def names(module: ModuleType) -> dict[str, Any]:
        return {name: _describe(getattr(module, name)) for name in sorted(module.__all__)}

    return {module.__name__: names(module) for module in MODULES}


def test_api_matches_the_recorded_contract() -> None:
    assert _public_api() == json.loads(SNAPSHOT.read_text(encoding="utf-8")), __doc__


def test_every_public_name_is_in_the_api_reference() -> None:
    reference = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`(\w+)", reference))
    for module in MODULES:
        assert set(module.__all__) - documented == set()


@pytest.mark.parametrize("name", sorted(rag_evaluation.__all__))
def test_public_names_have_a_docstring(name: str) -> None:
    value = getattr(rag_evaluation, name)
    if inspect.isclass(value) or inspect.isfunction(value):
        assert inspect.getdoc(value), f"{name} has no docstring"


@pytest.mark.parametrize("script", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.name)
def test_examples_use_only_the_public_api(script: Path) -> None:
    source = script.read_text("utf-8")
    modules = re.findall(r"^(?:from|import) (rag_evaluation[\w.]*)", source, re.M)
    assert modules
    assert set(modules) <= {module.__name__ for module in MODULES}


def test_importing_the_package_loads_no_optional_dependency() -> None:
    code = (
        "import sys, rag_evaluation, rag_evaluation.cli; "
        "print([m for m in ('yaml', 'openai', 'anthropic') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(_public_api(), indent=2) + "\n", encoding="utf-8")
