# RAG Evaluation Framework

[![PyPI](https://img.shields.io/pypi/v/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![Python](https://img.shields.io/pypi/pyversions/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![CI](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/rag-evaluation-framework.svg)](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/LICENSE)

**A lightweight, typed Python framework for evaluating and
regression-testing Retrieval-Augmented Generation (RAG) systems.
Provides deterministic retrieval metrics, LLM-based generation evaluation,
versioned golden datasets, saved baseline reports, and configurable CI/CD
quality gates, without locking you into any LLM provider.**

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
- **Custom Metrics:** Plug your own per-case metrics into `Evaluator(metrics=[...])`.
- **Async Execution:** `AsyncLLMJudge` and `Evaluator.aevaluate` with bounded concurrency.
- **Golden Datasets:** Versionable evaluation datasets with expected results.
- **Regression Testing:** Save a report as a baseline and detect quality drops in later runs.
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

See [examples/quickstart.py](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/examples/quickstart.py) for a runnable example.

## Documentation

- [Quickstart](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/quickstart.md)
- [Golden datasets](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/golden-datasets.md)
- [Quality gates in CI](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/ci-gates.md)
- [Reports and baselines](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/reports.md)
- [LangGraph](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/langgraph.md) and
  [ai-rag-common-framework](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/ai-rag-common-framework.md)
- [Custom metrics](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/custom-metrics.md)
- [Checking the judge against people](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/judge-validation.md)
- [Public API and stability](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/api.md)
- [Compatibility](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/compatibility.md)

## LLM judges

Generation metrics are scored by an LLM judge. Any object with
`complete(prompt) -> str` (or `async acomplete(prompt) -> str`) works, and
`CallableJudge` wraps a plain function. The built-in adapters need their extra:

```python
from rag_evaluation import AnthropicJudge, OpenAIJudge

judge = AnthropicJudge()                      # claude-haiku-5-5 by default
judge = AnthropicJudge("claude-sonnet-5-5")   # any current Claude model
judge = OpenAIJudge("gpt-4o-mini")
```

`AnthropicJudge` only sends `temperature` when you set it, because current
Claude models reject non-default sampling parameters.

LLM judges are not deterministic and can disagree with human reviewers. Treat
their scores as signals, and [compare them with your own labels](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/judge-validation.md)
before using them as hard CI gates.

## Custom metrics

Any object with a `name` and a `score(case, response)` method (or
`async ascore(case, response)`) is a metric. It returns a number in `[0, 1]`, a
`MetricResult`, or `None` to skip a case:

```python
from rag_evaluation import CallableMetric, Evaluator

def concise(case, response):
    return 1.0 if len(response.answer) <= 200 else 0.0

evaluator = Evaluator(metrics=[CallableMetric("concise", concise)])
```

Custom metrics show up in the report and can be used in `QualityGate`s. Names must
be unique and cannot reuse a built-in metric name. A metric that needs an LLM judge
takes it in its own constructor. See the [custom metrics guide](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/custom-metrics.md).

## Evaluating an existing pipeline

`StateAdapter` reads the answer and the retrieved documents from whatever your
pipeline returns, such as a LangGraph state:

```python
from rag_evaluation import Evaluator, StateAdapter

adapter = StateAdapter(answer="generation", documents="documents", doc_id="source")
pipeline = adapter.wrap(lambda case: graph.invoke({"question": case.query}))
report = Evaluator().evaluate(dataset, pipeline)
```

See the [LangGraph](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/langgraph.md) and
[ai-rag-common-framework](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/docs/ai-rag-common-framework.md)
guides. Use `adapter.awrap` with `graph.ainvoke` and `Evaluator.aevaluate`. Every argument is
optional: without them the adapter tries common field names and raises an error that
lists the available fields when none matches.

## Saved reports and baselines

`EvaluationReport.to_json()` writes a report you can keep as a baseline and pass
to `evaluate_gates(..., baseline=...)` in later runs. Each report records a
`schema_version` (`REPORT_SCHEMA_VERSION`, currently `1`). Reports saved by
earlier releases load as version 1, and a report written by a newer,
incompatible release is rejected with a clear error.

## Security

Answers, contexts, queries and reference answers are untrusted input to the
judge: a generated answer could try to instruct the judge to give it a high
score. The built-in metrics put each of these fields inside its own tag,
escape look-alike tags, and tell the judge to treat that text as data. This
reduces the risk but cannot remove it entirely, so keep humans in the loop for
high-stakes decisions. To report a vulnerability, see [SECURITY.md](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/SECURITY.md).

## Contributing

See [CONTRIBUTING.md](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/CONTRIBUTING.md) for the development setup and checks,
and [CHANGELOG.md](https://github.com/buhozurdo/rag-evaluation-framework/blob/main/CHANGELOG.md) for release history.
