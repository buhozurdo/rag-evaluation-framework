# Custom metrics

A custom metric scores one case with your own logic. It runs next to the built-in
metrics, appears in the report, and can be used in a `QualityGate`.

The complete script for this page is
[examples/custom_metrics.py](../examples/custom_metrics.py). CI runs it.

## Wrap a function

```python
from rag_evaluation import CallableMetric, Evaluator


def cites_source(case, response):
    if not response.retrieved_doc_ids:
        return None
    return float(any(f"[{doc_id}]" in response.answer for doc_id in response.retrieved_doc_ids))


evaluator = Evaluator(metrics=[CallableMetric("cites_source", cites_source)])
```

The function receives the `DatasetCase` and the `RAGResponse`. Put anything else a
metric needs in `DatasetCase.metadata` or `RAGResponse.metadata`.

## Write a class

Use a class when the metric has settings or needs an LLM judge. No base class is
needed: a `name` and a `score` method are enough.

```python
from rag_evaluation import MetricResult
from rag_evaluation.metrics import parse_judge_json


class Politeness:
    name = "politeness"

    def __init__(self, judge):
        self._judge = judge

    def score(self, case, response):
        raw = self._judge.complete(f"... <answer>{response.answer}</answer>")
        score, reason = parse_judge_json(raw)
        return MetricResult(name=self.name, score=score, reason=reason)
```

The framework never passes the evaluator's judge to a custom metric.

## What a metric can return

| Return value | Effect |
| --- | --- |
| A number from 0 to 1 | The score of the case |
| A `MetricResult` | The score, and a reason stored in the report |
| `None` | The metric does not apply; the case is left out of its average |
| A number outside 0 to 1, NaN or infinity | `ValueError` that names the metric |
| `True`, `False` or any other type | `TypeError` that names the metric |

If a metric returns `None` for every case, it is missing from the summary, and a gate
on it fails.

Names must be unique and cannot reuse a built-in name such as `mrr`, `faithfulness`
or `recall@5`.

## Sync and async

| The metric defines | `evaluate` | `aevaluate` |
| --- | --- | --- |
| `score` | Calls it | Runs it in a worker thread, so it must be thread-safe |
| `async ascore` | `TypeError` | Awaits it |
| Both | Calls `score` | Awaits `ascore` |

`CallableMetric` accepts a sync or an async function. An async function only works with
`aevaluate`.

## Limits of LLM metrics

- Scores vary between runs and between models. Measure that spread before you set
  `max_regression`.
- The answer is untrusted text. Delimit it and tell the judge that it is data. This
  lowers the risk that an answer talks the judge into a better score, but does not
  remove it.
- Compare the judge with your own labels before you block a release on its score.
