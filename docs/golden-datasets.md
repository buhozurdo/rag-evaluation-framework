# Golden datasets

A golden dataset is a list of questions with the results you expect. Keep it in git next
to your code.

## Fields of a case

| Field | Use |
| --- | --- |
| `id` | Unique name. Keep it stable so that reports stay comparable. |
| `query` | The question sent to your RAG system. |
| `expected_doc_ids` | Documents that should be retrieved. Enables Recall, Precision, NDCG and MRR. |
| `relevance_scores` | Graded relevance per document, 0 or higher, for NDCG. |
| `reference_answer` | The correct answer. Enables correctness and context metrics. |
| `metadata` | Anything else, for example tags or data for a custom metric. |

Only `id` and `query` are required. A metric is skipped for the cases that lack the field
it needs, and its average covers only the remaining cases.

A document with a positive `relevance_scores` value counts as expected even if it is not
in `expected_doc_ids`.

## File formats

YAML is the easiest to review. It needs the `[yaml]` extra:

```yaml
name: product-docs
version: 1.0.0
cases:
  - id: timeout-default
    query: What is the default request timeout?
    expected_doc_ids: [doc-config]
    reference_answer: The default request timeout is 30 seconds.
  - id: enable-cache
    query: How do I enable caching?
    relevance_scores: {doc-cache: 2, doc-config: 1}
```

```python
from rag_evaluation import GoldenDataset

dataset = GoldenDataset.from_yaml("evals/golden.yaml")
dataset = GoldenDataset.from_json("evals/golden.json")
dataset = GoldenDataset.from_jsonl(
    "evals/golden.jsonl", name="product-docs", version="1.0.0"
)
```

JSONL has one case per line and no place for the dataset name and version, so you pass
them yourself.

## Choosing cases

- Start with 20 to 50 real questions from logs or support tickets, not invented ones.
- Add a case for every bug you fix, so it cannot come back unnoticed.
- Include questions your documents cannot answer. Put the refusal you expect in
  `reference_answer` and leave `expected_doc_ids` empty.
- Use the ids your retriever returns. If it returns chunks, decide whether you expect
  chunk ids or source document ids, and use the same kind everywhere.

With few cases, one failure moves the average a lot: with 20 cases, one missed document
lowers Recall by 0.05. Set `max_regression` with that in mind.

## Versioning

Change `version` whenever you add, remove or edit a case, and rebuild the baseline in
the same pull request. Gates refuse to compare reports from different dataset names or
versions, because the averages would not mean the same thing.
