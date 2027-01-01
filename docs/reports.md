# Reports and baselines

`EvaluationReport.to_json()` saves a run. A **baseline** is a saved report you decided to
compare later runs with.

## What a report holds

| Field | Content |
| --- | --- |
| `schema_version` | Version of the file format |
| `dataset_name`, `dataset_version` | The dataset that was evaluated |
| `run_id`, `created_at` | Identify the run |
| `summary` | Average of each metric, over the cases where it applies |
| `cases` | Per case: `metrics`, `details` with the judge's reasons, and `error` if it failed |
| `metadata` | Your own values, plus the ones below |

The evaluator adds these to `metadata` when they apply:

| Key | Content |
| --- | --- |
| `avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms` | Latency of the responses |
| `judge_calls` | Calls made to the judge, including retries |
| `judge_input_tokens`, `judge_output_tokens` | Tokens used, for judges that report them |
| `judge_model`, `judge_prompt_version` | What produced the judge scores |

`details` and the judge's reasons are for people to read. Their wording can change in any
release.

## When two reports can be compared

| Difference | Result |
| --- | --- |
| Another dataset name or version | `ValueError`, or exit code 2 in `rag-regress` |
| Same version but different case ids | `ValueError`, or exit code 2 |
| A gated metric is missing from either report | The gate fails |
| The current report has failed cases | The check fails, unless `max_failed_cases` allows them |
| The baseline has failed cases | Warning |
| Another judge model or prompt version | Warning |
| No `cases` in one of the reports | Accepted, only the averages are compared |

An edited question with the same id cannot be detected. Change the dataset version
whenever you touch a case.

The judge model is known only if the judge has a `model` attribute. `OpenAIJudge` and
`AnthropicJudge` do. Add one to your own judge to get the warning.

## Format compatibility

- Every release reads reports with the same or an older `schema_version`. Files without
  one were written before 0.3.0 and are read as version 1.
- A report with a newer `schema_version` is rejected, with a message that asks you to
  upgrade.
- The version goes up only when an older release would misread the file: a field is
  removed, renamed, or changes its meaning or type.
- New optional fields do not raise it. Older releases ignore fields they do not know.

## Migrating old baselines

Baselines saved by 0.1 to 0.4 load without changes. Rebuild one if:

- It holds NaN, infinite or boolean scores, which are now rejected.
- You added or removed cases without changing the dataset version.
- It has judge scores from 0.2 or earlier. The judge prompts changed in 0.3.0.
