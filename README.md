# RAG Evaluation Framework

[![PyPI](https://img.shields.io/pypi/v/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![Python](https://img.shields.io/pypi/pyversions/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![CI](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/rag-evaluation-framework.svg)](LICENSE)

**A lightweight, typed Python framework for evaluating, benchmarking,
and regression-testing Retrieval-Augmented Generation (RAG) systems.
Provides deterministic retrieval metrics, LLM-based generation evaluation,
reproducible benchmarks, and configurable CI/CD quality gates — without
locking you into any LLM provider.**

---

## Overview

RAG Evaluation Framework provides a modular evaluation layer for measuring
the quality, reliability, and consistency of Retrieval-Augmented Generation
systems.

It separates evaluation from RAG implementation, allowing different
pipelines, retrieval strategies, embedding models, and LLM providers to be
evaluated through a common set of contracts and metrics.

### Core Capabilities

- **Retrieval Evaluation:** Recall@K, Precision@K, MRR, and NDCG.
- **Generation Evaluation:** Faithfulness and Answer Relevancy.
- **Reference-Based Evaluation:** Answer Correctness, Context Precision, and Context Recall,
  scored automatically for cases that define a `reference_answer`.
- **Async Execution:** `AsyncLLMJudge` and `Evaluator.aevaluate` with bounded concurrency.
- **Golden Datasets:** Versionable evaluation datasets with expected results.
- **Regression Testing:** Compare evaluation runs and detect quality degradation.
- **Quality Gates:** Configurable thresholds for automated CI/CD validation.
- **Provider Agnostic:** Integrate different LLM providers through adapters.

---

## Installation

```bash
pip install rag-evaluation-framework
```

Optional extras:

```bash
pip install "rag-evaluation-framework[openai]"
pip install "rag-evaluation-framework[anthropic]"
pip install "rag-evaluation-framework[yaml]"
```

## Quickstart

```python
from rag_evaluation import (
    CallableJudge,
    DatasetCase,
    Evaluator,
    GoldenDataset,
    QualityGate,
    RAGResponse,
    evaluate_gates,
)

dataset = GoldenDataset(
    name="product-docs",
    version="0.1.0",
    cases=[
        DatasetCase(
            id="case-1",
            query="What is the default request timeout?",
            expected_doc_ids=["doc-config"],
        )
    ],
)

responses = [
    RAGResponse(
        case_id="case-1",
        retrieved_doc_ids=["doc-config", "doc-faq"],
        contexts=["The default request timeout is 30 seconds."],
        answer="The default request timeout is 30 seconds.",
    )
]

judge = CallableJudge(lambda _prompt: '{"score": 0.95, "reason": "Grounded and relevant."}')
report = Evaluator(k_values=(2,), judge=judge).evaluate(dataset, responses)

gates = [
    QualityGate(metric="recall@2", min_score=0.8),
    QualityGate(metric="faithfulness", min_score=0.85),
]
result = evaluate_gates(report, gates)
assert result.passed, result.summary_text()
```

See [examples/quickstart.py](examples/quickstart.py) for a runnable example.
