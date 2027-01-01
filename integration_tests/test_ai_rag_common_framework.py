"""End-to-end checks against the real ai-rag-common-framework package."""

from __future__ import annotations

import asyncio

import ai_rag_common_framework_pipeline as example
from common_framework.agents.workflow import StateGraph
from common_framework.rag.models import Document, SearchResult

from rag_evaluation import StateAdapter


def test_engine_reports_source_document_ids() -> None:
    report = asyncio.run(example.arun())
    assert report.summary["recall@3"] == 1.0
    assert report.metadata["avg_latency_ms"] > 0


def test_workflow_result_state() -> None:
    document = Document(id="doc-config", content="30 seconds")

    def answer(state: dict) -> dict:
        return {"answer": "30 s", "sources": [SearchResult(document=document, score=0.9)]}

    graph = StateGraph().add_node("answer", answer).set_entry_point("answer")
    result = asyncio.run(graph.run({"question": "timeout?"}))

    response = StateAdapter(answer="state.answer", documents="state.sources").to_response(
        "timeout", result
    )
    assert response.answer == "30 s"
    assert response.retrieved_doc_ids == ["doc-config"]
