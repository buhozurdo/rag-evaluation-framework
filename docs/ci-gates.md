# Quality gates in CI

A gate fails the build when a metric is too low or drops too far from a saved baseline.
Keep these files in your repository:

```text
evals/
  golden.yaml     the golden dataset
  run_evals.py    runs your RAG system and saves report.json
  gates.toml      the limits
  baseline.json   a report you accepted earlier
```

## The evaluation script

```python
from pathlib import Path

from my_app import rag_pipeline  # your code: takes a DatasetCase, returns a RAGResponse

from rag_evaluation import AnthropicJudge, Evaluator, GoldenDataset

HERE = Path(__file__).parent

dataset = GoldenDataset.from_yaml(HERE / "golden.yaml")
report = Evaluator(k_values=(5,), judge=AnthropicJudge()).evaluate(dataset, rag_pipeline)
report.to_json(HERE / "report.json")
```

## The gates

```toml
[gates]
"recall@5" = { min_score = 0.80, max_regression = 0.02 }
mrr = { max_regression = 0.05 }
faithfulness = { min_score = 0.80, max_regression = 0.05 }
```

- `min_score` is the lowest average allowed.
- `max_regression` is the largest drop allowed from the baseline. It needs `--baseline`.

Quote names that contain `@`. A misspelled setting is an error, not an ignored line.

## The check

```bash
rag-regress check evals/report.json --gates evals/gates.toml --baseline evals/baseline.json
```

| Exit code | Meaning |
| --- | --- |
| 0 | Every gate passed |
| 1 | At least one gate failed |
| 2 | The inputs cannot be checked, for example a missing file or a baseline from another dataset version |

A report with cases that failed to evaluate does not pass. `--max-failed-cases 2` allows
up to two.

The command only reads files. It does not run your RAG system or call the judge.

The same check from Python:

```python
from rag_evaluation import EvaluationReport, QualityGate, evaluate_gates

result = evaluate_gates(
    EvaluationReport.from_json("evals/report.json"),
    [QualityGate(metric="recall@5", min_score=0.80, max_regression=0.02)],
    baseline=EvaluationReport.from_json("evals/baseline.json"),
)
print(result.summary_text())
```

## GitHub Actions

```yaml
name: RAG evals

on:
  pull_request:

permissions:
  contents: read

jobs:
  evals:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip install -e . "rag-evaluation-framework[yaml,anthropic]"
      - run: python evals/run_evals.py
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      - run: rag-regress check evals/report.json --gates evals/gates.toml --baseline evals/baseline.json
      - uses: actions/upload-artifact@v7
        if: always()
        with:
          name: rag-eval-report
          path: evals/report.json
```

GitHub does not pass secrets to workflows triggered from forks, so judge metrics cannot
run on those pull requests.

To show the result on the summary page of the job, replace the check step with:

```yaml
      - run: >
          rag-regress check evals/report.json --gates evals/gates.toml
          --baseline evals/baseline.json --format markdown >> "$GITHUB_STEP_SUMMARY"
```

The step still fails when a gate fails. `--format json` prints the full result for other
tools.

## Comparing two configurations

To choose between chunk sizes, models or prompts, run the same dataset with each one and
compare the reports:

```bash
rag-regress compare chunks-256.json chunks-512.json
```

```text
| Metric | chunks-256 | chunks-512 |
| --- | ---: | ---: |
| recall@5 | 0.8000 | 0.9000 (+0.1000) |
| p95_latency_ms | 410 | 530 (+120) |
```

Differences are against the first report. You can pass more than two. From Python, use
`compare_reports({"chunks-256": a, "chunks-512": b})`.

A small difference on a small dataset can be noise. Look at the cases that changed before
you decide.

## Managing the baseline

Create it by copying a report you accept: `cp evals/report.json evals/baseline.json`.

Update it in its own pull request, so that accepting a lower score is a decision someone
reviews. You need a new one when you change the dataset version, the judge model or the
judge prompts. [Reports and baselines](reports.md) explains which differences are errors
and which are warnings.

Start by gating on retrieval metrics, which do not vary between runs. Before you gate on
judge metrics, run the same code several times and set `max_regression` above the spread
you see.
