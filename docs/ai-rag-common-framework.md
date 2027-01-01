# ai-rag-common-framework

`RAGEngine.query` returns an answer with its sources, and `StateAdapter` reads both
without any configuration.

The complete script is
[examples/ai_rag_common_framework_pipeline.py](../examples/ai_rag_common_framework_pipeline.py).
CI runs it against the latest release of the framework.

```python
from rag_evaluation import Evaluator, StateAdapter

pipeline = StateAdapter().awrap(lambda case: engine.query(case.query, top_k=5))
report = await Evaluator(k_values=(5,)).aevaluate(dataset, pipeline)
```

## Document ids

The engine splits each document into chunks with random ids and stores the original id in
the `parent_id` metadata. The adapter reads `parent_id` first, so `expected_doc_ids` must
hold the ids you gave to `Document(id=...)`.

Without an explicit id, `Document` generates a random one that changes every time you
ingest. Set ids yourself, or use a metadata key you control:

```python
StateAdapter(doc_id="source")
```

Several chunks of one document count as one result.

## Workflows

A `StateGraph` run returns a `WorkflowResult` with your fields under `state`:

```python
StateAdapter(answer="state.answer", documents="state.sources")
```

## Caching

If the engine has a semantic cache, turn it off for evaluations. A cached answer skips
the retrieval you want to measure.
