"""Tests for StateAdapter."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from rag_evaluation import DatasetCase, Evaluator, GoldenDataset, StateAdapter


def _doc(text: str, doc_id: str | None = None, **metadata: Any) -> SimpleNamespace:
    """Shaped like a LangChain Document."""
    return SimpleNamespace(page_content=text, id=doc_id, metadata=metadata)


def _dataset() -> GoldenDataset:
    return GoldenDataset(
        name="d", cases=[DatasetCase(id="a", query="q", expected_doc_ids=["doc-1"])]
    )


def test_reads_a_langgraph_style_state() -> None:
    state = {
        "question": "q",
        "documents": [_doc("one", source="doc-1"), _doc("two", source="doc-2")],
        "generation": "the answer",
    }
    response = StateAdapter().to_response("a", state, latency_ms=3.0)
    assert response.case_id == "a"
    assert response.answer == "the answer"
    assert response.contexts == ["one", "two"]
    assert response.retrieved_doc_ids == ["doc-1", "doc-2"]
    assert response.latency_ms == 3.0


def test_reads_search_results_from_an_object() -> None:
    chunk = SimpleNamespace(id="chunk-uuid", content="text", metadata={"parent_id": "doc-1"})
    result = SimpleNamespace(
        answer="yes", sources=[SimpleNamespace(document=chunk, score=0.9)], model="m"
    )
    response = StateAdapter().to_response("a", result)
    assert response.retrieved_doc_ids == ["doc-1"]
    assert response.contexts == ["text"]


def test_reads_scored_pairs_and_dict_documents() -> None:
    state = {"answer": "x", "docs": [({"id": 7, "text": "t"}, 0.5)]}
    response = StateAdapter().to_response("a", state)
    assert response.retrieved_doc_ids == ["7"]
    assert response.contexts == ["t"]


def test_document_field_holding_text_is_not_a_wrapper() -> None:
    state = {"answer": "x", "docs": [{"id": "d", "document": "name.pdf", "text": "t"}]}
    assert StateAdapter().to_response("a", state).contexts == ["t"]


def test_explicit_selectors() -> None:
    state = {
        "result": {"text": "deep"},
        "hits": [_doc("one", "random-uuid", slug="doc-1")],
        "answer": "ignored",
    }
    adapter = StateAdapter(answer="result.text", documents=lambda s: s["hits"], doc_id="slug")
    response = adapter.to_response("a", state)
    assert response.answer == "deep"
    assert response.retrieved_doc_ids == ["doc-1"]


def test_doc_id_can_be_a_field_or_a_function() -> None:
    state = {"answer": "x", "docs": [{"key": "k1", "text": "t"}]}
    assert StateAdapter(doc_id="key").to_response("a", state).retrieved_doc_ids == ["k1"]
    upper = StateAdapter(doc_id=lambda doc: doc["key"].upper())
    assert upper.to_response("a", state).retrieved_doc_ids == ["K1"]


def test_ready_made_ids() -> None:
    state = {"answer": "x", "contexts": ["t"], "retrieved_doc_ids": ["d1"], "ranked": ["d2"]}
    assert StateAdapter().to_response("a", state).retrieved_doc_ids == ["d1"]
    explicit = StateAdapter(doc_ids="ranked")
    assert explicit.to_response("a", state).retrieved_doc_ids == ["d2"]


def test_text_contexts_have_no_ids() -> None:
    response = StateAdapter().to_response("a", {"answer": "x", "context": "only text"})
    assert response.contexts == ["only text"]
    assert response.retrieved_doc_ids == []


@pytest.mark.parametrize(
    "message",
    [
        SimpleNamespace(type="ai", content="hi"),
        {"role": "assistant", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "h"}, {"type": "x"}, "i"]},
    ],
)
def test_falls_back_to_the_last_assistant_message(message: Any) -> None:
    state = {
        "messages": [{"role": "assistant", "content": "old"}, message, {"role": "user"}],
        "documents": None,
    }
    response = StateAdapter().to_response("a", state)
    assert response.answer == "hi"
    assert response.contexts == []


def test_none_answer_is_empty() -> None:
    assert StateAdapter().to_response("a", {"answer": None, "docs": []}).answer == ""


@pytest.mark.parametrize(
    ("adapter", "state", "match"),
    [
        (StateAdapter(), {"docs": [], "foo": 1}, "No answer found.*docs, foo"),
        (StateAdapter(), {"docs": [], "messages": [{"role": "user"}]}, "No answer found"),
        (StateAdapter(), {"answer": "x"}, "No retrieved documents found"),
        (StateAdapter(answer="a.b"), {"a": {}, "docs": []}, "from 'a.b'"),
        (StateAdapter(), {"answer": 3, "docs": []}, "got int"),
        (StateAdapter(), {"answer": "x", "docs": {"a": 1}}, "must be a list, got dict"),
        (StateAdapter(), {"answer": "x", "docs": 3}, "must be a list, got int"),
        (StateAdapter(), {"answer": "x", "docs": [_doc("t")]}, "has no id"),
        (StateAdapter(), {"answer": "x", "docs": [{"id": "d"}]}, "has no text"),
        (StateAdapter(doc_id="nope"), {"answer": "x", "docs": [_doc("t", "d")]}, "document id"),
        (StateAdapter(), object(), "No retrieved documents found.*none"),
    ],
)
def test_missing_data_is_an_error(adapter: StateAdapter, state: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        adapter.to_response("a", state)


def test_doc_id_and_doc_ids_are_exclusive() -> None:
    with pytest.raises(ValueError, match="not both"):
        StateAdapter(doc_id="a", doc_ids="b")


def test_wrap_works_with_evaluate() -> None:
    pipeline = StateAdapter().wrap(
        lambda case: {"answer": case.query, "docs": [_doc("t", source="doc-1")]}
    )
    report = Evaluator(k_values=(1,)).evaluate(_dataset(), pipeline)
    assert report.summary["recall@1"] == 1.0
    assert report.metadata["avg_latency_ms"] >= 0.0


def test_awrap_works_with_aevaluate() -> None:
    async def invoke(case: DatasetCase) -> dict[str, Any]:
        await asyncio.sleep(0)
        return {"answer": case.query, "docs": [_doc("t", source="doc-1")]}

    report = asyncio.run(
        Evaluator(k_values=(1,)).aevaluate(_dataset(), StateAdapter().awrap(invoke))
    )
    assert report.summary["recall@1"] == 1.0
    assert report.metadata["avg_latency_ms"] >= 0.0
