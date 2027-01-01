"""Core data models for datasets, RAG outputs, and evaluation reports."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from rag_evaluation._validation import FiniteNumber, NonNegativeNumber, UnitNumber

REPORT_SCHEMA_VERSION = 1
"""Version of the ``EvaluationReport`` JSON format written by this release.

Raised only when an older release would misread a new report: a field is removed,
renamed, or changes its meaning or type. Adding an optional field does not raise it,
because older releases ignore fields they do not know. Every 1.x release reads all
earlier versions. Reports without a version were written before 0.3.0 and are read as
version 1.
"""


def _load_yaml_module() -> Any:
    try:
        return importlib.import_module("yaml")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyYAML is required for YAML dataset operations. "
            "Install it with: pip install 'rag-evaluation-framework[yaml]'"
        ) from exc


class DatasetCase(BaseModel):
    """Single evaluation test case in a golden dataset."""

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_doc_ids: list[str] = Field(default_factory=list)
    relevance_scores: dict[str, NonNegativeNumber] = Field(default_factory=dict)
    reference_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GoldenDataset(BaseModel):
    """Versioned collection of evaluation cases."""

    name: str = Field(min_length=1)
    version: str = Field(default="0.1.0", min_length=1)
    description: str = ""
    cases: list[DatasetCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_case_ids(self) -> GoldenDataset:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate case id '{case.id}' in dataset '{self.name}'.")
            seen.add(case.id)
        return self

    def to_json(self, path: str | Path) -> Path:
        """Serialize the dataset to a JSON file."""
        target = Path(path)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> GoldenDataset:
        """Load a dataset from a JSON file."""
        raw = Path(path).read_text(encoding="utf-8")
        return cls.model_validate_json(raw)

    @classmethod
    def from_jsonl(
        cls, path: str | Path, *, name: str, version: str, description: str = ""
    ) -> GoldenDataset:
        """Load a dataset from a JSONL file with one case per line; blank lines are skipped.

        JSONL has no place for dataset fields, so ``name`` and ``version`` are required:
        they decide whether a saved baseline can be compared with a new report.
        """
        cases: list[DatasetCase] = []
        with Path(path).open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    cases.append(DatasetCase.model_validate_json(line))
                except ValueError as exc:
                    raise ValueError(f"Invalid case in {path}, line {number}: {exc}") from exc
        return cls(name=name, version=version, description=description, cases=cases)

    def to_yaml(self, path: str | Path) -> Path:
        """Serialize the dataset to a YAML file (requires PyYAML)."""
        yaml_mod = _load_yaml_module()
        target = Path(path)
        target.write_text(
            yaml_mod.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_yaml(cls, path: str | Path) -> GoldenDataset:
        """Load a dataset from a YAML file (requires PyYAML)."""
        yaml_mod = _load_yaml_module()
        data = yaml_mod.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


class RAGResponse(BaseModel):
    """Observed output produced by a RAG system for a single case."""

    case_id: str = Field(min_length=1)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)
    answer: str = ""
    latency_ms: NonNegativeNumber | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricResult(BaseModel):
    """Normalized score and optional explanation for a single metric."""

    name: str = Field(min_length=1)
    score: UnitNumber
    reason: str = ""


class CaseEvaluation(BaseModel):
    """Evaluation outcome for a single dataset case.

    ``error`` is set, and ``metrics`` is empty, when the case failed in a run with
    ``continue_on_error``.
    """

    case_id: str = Field(min_length=1)
    metrics: dict[str, FiniteNumber] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class EvaluationReport(BaseModel):
    """Aggregated evaluation report for a dataset run.

    ``schema_version`` lets a saved baseline be checked before it is compared: a
    report written by a newer, incompatible release is rejected with a clear error
    instead of producing silently wrong regression results.
    """

    schema_version: int = Field(default=REPORT_SCHEMA_VERSION, ge=1)
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: dict[str, FiniteNumber] = Field(default_factory=dict)
    cases: list[CaseEvaluation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _reject_newer_schema(cls, value: int) -> int:
        if value > REPORT_SCHEMA_VERSION:
            raise ValueError(
                f"Report schema_version {value} is newer than the supported version "
                f"{REPORT_SCHEMA_VERSION}. Upgrade rag-evaluation-framework to read it."
            )
        return value

    @property
    def failed_case_ids(self) -> list[str]:
        """Ids of the cases that could not be evaluated."""
        return [case.case_id for case in self.cases if case.error is not None]

    def to_json(self, path: str | Path) -> Path:
        """Persist the report as JSON for future baseline comparisons."""
        target = Path(path)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> EvaluationReport:
        """Load a previously saved evaluation report from JSON."""
        raw = Path(path).read_text(encoding="utf-8")
        return cls.model_validate_json(raw)
