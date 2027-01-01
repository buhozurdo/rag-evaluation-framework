# Checking the judge against people

An LLM judge can be wrong, and it can be wrong in the same way every time. Before a judge
metric blocks a release, compare it with labels from people.

**This project has not published agreement numbers for its built-in prompts.** They depend
on your documents, your language and the judge model, so measure them on your own data.

## 1. Label some answers

Take 50 or more answers from your own system. Include bad ones: if almost everything is
correct, the numbers say little. For each answer and metric, write 1 if it is acceptable
and 0 if it is not. Label before you look at the judge's scores.

```json
{"timeout-default": 1, "enable-cache": 0, "rotate-key": 1}
```

If two people can label the same answers, do it. The judge cannot be expected to agree
with people more than they agree with each other.

## 2. Measure the agreement

```python
import json

from rag_evaluation import EvaluationReport, judge_agreement

report = EvaluationReport.from_json("evals/report.json")
labels = json.load(open("evals/faithfulness-labels.json"))

result = judge_agreement(report, "faithfulness", labels, threshold=0.8)
print(result.model_dump_json(indent=2))
```

`threshold` is the score from which you consider an answer acceptable.

| Field | Meaning |
| --- | --- |
| `agreement` | Share of cases with the same verdict |
| `kappa` | The same, corrected for chance: 1 is perfect, 0 is chance |
| `false_passes` | Cases the judge accepted and the person rejected |
| `false_failures` | Cases the judge rejected and the person accepted |
| `bias` | Average of judge minus person; positive means the judge is generous |
| `mean_absolute_error` | Average distance between both scores |

Look at `kappa` and not only at `agreement`. If 95 % of the answers are good, a judge that
accepts everything has an agreement of 0.95 and a kappa of 0.

## 3. Decide

- Read every case in `false_passes`. Those are the errors a gate would let through.
- If the judge is often wrong, try another judge model, or write a
  [custom metric](custom-metrics.md) with a rubric for your domain.
- If it stays unreliable, report the metric but do not gate on it.

Repeat the check when you change the judge model, or when a release raises
`judge_prompt_version` (see [Reports and baselines](reports.md)).
