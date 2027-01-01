"""End-to-end checks against the real LangGraph package."""

from __future__ import annotations

import asyncio

import langgraph_pipeline as example
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from rag_evaluation import EvaluationReport, QualityGate, StateAdapter, evaluate_gates


def test_sync_and_async_graphs_give_the_same_scores() -> None:
    sync_report, async_report = example.run(), asyncio.run(example.arun())
    assert sync_report.summary == async_report.summary
    assert sync_report.summary["recall@1"] == 1.0
    assert sync_report.summary["mrr"] == 1.0
    assert sync_report.metadata["avg_latency_ms"] > 0


def test_regression_is_caught(monkeypatch, tmp_path) -> None:
    baseline = EvaluationReport.from_json(example.run().to_json(tmp_path / "baseline.json"))
    monkeypatch.setattr(example, "CORPUS", example.CORPUS[1:])
    gate = QualityGate(metric="recall@2", max_regression=0.05)
    result = evaluate_gates(example.run(), [gate], baseline=baseline)
    assert not result.passed


def test_message_based_graph() -> None:
    class ChatState(MessagesState):
        documents: list

    def reply(state: ChatState) -> dict:
        return {"messages": [AIMessage("30 seconds")], "documents": example.CORPUS[:1]}

    builder = StateGraph(ChatState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    state = builder.compile().invoke({"messages": [HumanMessage("timeout?")]})

    response = StateAdapter().to_response("timeout", state)
    assert response.answer == "30 seconds"
    assert response.retrieved_doc_ids == ["doc-config"]
