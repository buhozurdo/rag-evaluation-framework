"""Evaluate a LangGraph graph. Needs: pip install langgraph"""

import asyncio
import operator
import re
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from rag_evaluation import (
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    QualityGate,
    StateAdapter,
    evaluate_gates,
)

CORPUS = [
    Document("The default request timeout is 30 seconds.", metadata={"source": "doc-config"}),
    Document("Set cache.enabled=true to turn on caching.", metadata={"source": "doc-cache"}),
    Document("Rotate an API key from the security page.", metadata={"source": "doc-keys"}),
]

DATASET = GoldenDataset(
    name="langgraph-demo",
    version="1.0.0",
    cases=[
        DatasetCase(
            id="timeout",
            query="What is the default request timeout?",
            expected_doc_ids=["doc-config"],
        ),
        DatasetCase(
            id="caching", query="How do I turn on caching?", expected_doc_ids=["doc-cache"]
        ),
    ],
)


class RAGState(TypedDict):
    question: str
    documents: list[Document]
    generation: str
    steps: Annotated[list[str], operator.add]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def retrieve(state: RAGState) -> dict[str, object]:
    """Keyword search. Replace it with your retriever."""
    question = _words(state["question"])
    ranked = sorted(CORPUS, key=lambda doc: -len(question & _words(doc.page_content)))
    return {"documents": ranked[:2], "steps": ["retrieve"]}


def generate(state: RAGState) -> dict[str, object]:
    """Quote the best document. Replace it with your LLM."""
    return {"generation": state["documents"][0].page_content, "steps": ["generate"]}


def build_graph():
    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


def run() -> EvaluationReport:
    graph = build_graph()
    adapter = StateAdapter(answer="generation", documents="documents", doc_id="source")
    pipeline = adapter.wrap(lambda case: graph.invoke({"question": case.query}))
    return Evaluator(k_values=(1, 2)).evaluate(DATASET, pipeline)


async def arun() -> EvaluationReport:
    graph = build_graph()
    adapter = StateAdapter(answer="generation", documents="documents", doc_id="source")
    pipeline = adapter.awrap(lambda case: graph.ainvoke({"question": case.query}))
    return await Evaluator(k_values=(1, 2)).aevaluate(DATASET, pipeline)


if __name__ == "__main__":
    report = asyncio.run(arun())
    print(evaluate_gates(report, [QualityGate(metric="recall@1", min_score=1.0)]).summary_text())
