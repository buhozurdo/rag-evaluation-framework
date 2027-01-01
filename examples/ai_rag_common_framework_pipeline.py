"""Evaluate an ai-rag-common-framework engine. Needs: pip install ai-rag-common-framework"""

import asyncio
from typing import Any

from common_framework.core.llm import BaseLLMClient, ChatResponse
from common_framework.rag.engine import RAGEngine
from common_framework.rag.models import Document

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
    Document(id="doc-config", content="The default request timeout is 30 seconds."),
    Document(id="doc-cache", content="Set cache.enabled=true to turn on caching."),
    Document(id="doc-keys", content="Rotate an API key from the security page."),
]

DATASET = GoldenDataset(
    name="common-framework-demo",
    version="1.0.0",
    cases=[
        DatasetCase(
            id="timeout", query="default request timeout", expected_doc_ids=["doc-config"]
        ),
        DatasetCase(id="caching", query="turn on caching", expected_doc_ids=["doc-cache"]),
    ],
)


class OfflineLLM(BaseLLMClient):
    """Returns a fixed answer so the example needs no API key. Use a real client instead."""

    async def complete(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="See the retrieved documents.", model="offline")

    async def structured_complete(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


async def arun() -> EvaluationReport:
    engine = RAGEngine(llm_client=OfflineLLM())
    await engine.ingest_documents(CORPUS)
    # The engine gives each chunk a random id and keeps the document's id in "parent_id",
    # which the adapter reads by default.
    pipeline = StateAdapter().awrap(lambda case: engine.query(case.query, top_k=3))
    return await Evaluator(k_values=(1, 3)).aevaluate(DATASET, pipeline)


if __name__ == "__main__":
    report = asyncio.run(arun())
    print(evaluate_gates(report, [QualityGate(metric="recall@3", min_score=1.0)]).summary_text())
