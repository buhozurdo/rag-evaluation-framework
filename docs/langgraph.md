# LangGraph

`StateAdapter` reads the answer and the documents from the state a graph returns. This
package does not install or import LangGraph.

The complete script is [examples/langgraph_pipeline.py](../examples/langgraph_pipeline.py).
CI runs it against the latest LangGraph release.

## Evaluate a graph

```python
from rag_evaluation import Evaluator, StateAdapter

graph = builder.compile()
adapter = StateAdapter(answer="generation", documents="documents", doc_id="source")

report = Evaluator().evaluate(
    dataset, adapter.wrap(lambda case: graph.invoke({"question": case.query}))
)
```

With an async graph:

```python
report = await Evaluator().aevaluate(
    dataset, adapter.awrap(lambda case: graph.ainvoke({"question": case.query}))
)
```

`wrap` and `awrap` also record the latency of each case.

## Point the adapter at your state

| Argument | Reads | Without it |
| --- | --- | --- |
| `answer` | The final answer | `answer`, `generation`, `response` or `output`, then the last assistant message in `messages` |
| `documents` | The retrieved documents | `documents`, `sources`, `source_documents`, `retrieved_docs`, `docs`, `contexts` or `context` |
| `doc_id` | The id of each document | Metadata `doc_id` or `parent_id`, the document's `id`, then metadata `id` or `source` |
| `doc_ids` | A ready-made list of ids in the state | `retrieved_doc_ids` or `doc_ids` |

Each one takes a field name, a dotted path such as `"result.answer"`, or a function:

```python
adapter = StateAdapter(documents=lambda state: state["rounds"][-1]["documents"])
```

**Set `doc_id` when you use a vector store.** Many stores give each chunk a random id.
The adapter would read that id, it would not match your golden dataset, and Recall would
be zero.

If a field does not exist, or a document has no id, the adapter raises `ValueError` and
lists the fields it found.

## Graphs with a checkpointer

Use a different thread for every case. Otherwise the history of one case leaks into the
next:

```python
adapter.wrap(
    lambda case: graph.invoke(
        {"question": case.query},
        {"configurable": {"thread_id": f"eval-{run_id}-{case.id}"}},
    )
)
```
