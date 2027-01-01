# Quickstart

You need Python 3.11 or newer.

```bash
pip install rag-evaluation-framework
```

An evaluation has three parts: a **golden dataset** with questions and expected
results, the **responses** of your RAG system, and an **evaluator** that scores them.

## 1. Score retrieval

Retrieval metrics compare document ids. They need no LLM and always give the same
result.

```python
from rag_evaluation import DatasetCase, Evaluator, GoldenDataset, RAGResponse

dataset = GoldenDataset(
    name="product-docs",
    version="1.0.0",
    cases=[
        DatasetCase(
            id="timeout-default",
            query="What is the default request timeout?",
            expected_doc_ids=["doc-config"],
            reference_answer="The default request timeout is 30 seconds.",
        )
    ],
)


def pipeline(case: DatasetCase) -> RAGResponse:
    # Call your RAG system here with case.query.
    return RAGResponse(
        case_id=case.id,
        retrieved_doc_ids=["doc-config", "doc-faq"],
        contexts=["The default request timeout is 30 seconds."],
        answer="It is 30 seconds.",
    )


report = Evaluator(k_values=(2,)).evaluate(dataset, pipeline)
print(report.summary)
# {'recall@2': 1.0, 'precision@2': 0.5, 'ndcg@2': 1.0, 'mrr': 1.0}
```

If you already have the responses, pass a list of `RAGResponse` instead of a function.
If your system returns its own objects, [`StateAdapter`](langgraph.md) can convert them.

## 2. Score the answers with an LLM judge

```bash
pip install "rag-evaluation-framework[anthropic]"   # or [openai]
```

```python
from rag_evaluation import AnthropicJudge, Evaluator

evaluator = Evaluator(judge=AnthropicJudge())
```

The judge reads its API key from the provider's usual environment variable. Any object
with a `complete(prompt) -> str` method works as a judge too.

| Metric | Question it answers | Needs `reference_answer` |
| --- | --- | --- |
| `faithfulness` | Do the contexts support the answer? | No |
| `answer_relevancy` | Does the answer address the query? | No |
| `answer_correctness` | Does the answer agree with the reference? | Yes |
| `context_precision` | Are the useful contexts ranked first? | Yes |
| `context_recall` | Do the contexts cover the reference? | Yes |

Each metric costs one judge call per case, so a case with a reference answer costs up
to five. Use `Evaluator(include_reference_metrics=False)` to skip the last three.

## 3. Run cases in parallel

```python
import asyncio

report = asyncio.run(evaluator.aevaluate(dataset, pipeline, max_concurrency=5))
```

`max_concurrency` limits how many cases are in progress at once and, separately, how many
judge and custom metric calls run at once. Set it below your provider's rate limit.

`aevaluate` accepts sync and async pipelines. A sync pipeline blocks the event loop
while it runs, so use an async one to gain speed.

The report keeps the order of the dataset. If a case fails, the cases still running are
cancelled and the error is raised.

## 4. Handle failures

By default, the first error stops the run. For long runs with a real judge, use:

```python
evaluator = Evaluator(judge=AnthropicJudge(timeout=30), judge_retries=2)
report = evaluator.evaluate(dataset, pipeline, continue_on_error=True)
print(report.failed_case_ids)
```

- `timeout` and `max_retries` on `OpenAIJudge` and `AnthropicJudge` configure the
  provider's SDK, which already retries rate limits and network errors.
- `judge_retries` repeats the whole metric, so it also covers a reply that is not valid
  JSON.
- `continue_on_error` records the error of a failed case and goes on. That case has no
  scores and is left out of the averages, so [gates](ci-gates.md) fail on a report with
  failed cases unless you allow some.

## 5. Save the report

```python
report.to_json("report.json")
```

The report holds the averages in `summary`, and the scores and the judge's reasons for
each case in `cases`. `metadata` has the average, p50 and p95 latency, the number of judge
calls and, for the built-in judges, the tokens they used. Next, [fail a pull request when quality drops](ci-gates.md).
