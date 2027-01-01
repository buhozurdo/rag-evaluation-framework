# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). While the version is below 1.0.0,
a minor release (0.x.0) may contain breaking changes; they are listed under
**Changed** with upgrade notes.

## [Unreleased]

## [1.0.0] - Unreleased

The public API is now stable. [Public API and stability](docs/api.md) says what that
covers.

### Upgrading from 0.4

Most code works without changes. Check these points:

- **Numbers are validated.** Scores, report averages, relevance, latency and gate limits
  no longer accept NaN, infinity or booleans. `k`, `k_values` and `max_concurrency` only
  accept integers of 1 or more, so `k=2.5` or `k=True` raise `ValueError`. A saved report
  with such a value no longer loads; rebuild it.
- **Baselines must match.** `evaluate_gates` raises `ValueError` when the baseline has
  another dataset name, dataset version or set of case ids. It used to compare them
  silently. Change the dataset version when you add or remove cases, and rebuild the
  baseline.
- **`max_concurrency` limits more.** In `aevaluate` it now also limits judge and custom
  metric calls across all cases. It only limited cases before, so the default of 10 could
  send 50 judge calls at once. Raise it if a run becomes slower and your provider allows
  more parallel calls.
- **Provider packages.** The `openai` extra needs `openai>=1.55.3` and the `anthropic`
  extra needs `anthropic>=0.40`. Older versions crash with current releases of `httpx`.

### Added

- `rag-regress check REPORT --gates gates.toml [--baseline FILE]` checks a saved
  report from CI. It exits with 0 when every gate passes, 1 when a gate fails and
  2 when the inputs cannot be checked (missing or invalid file, or a baseline from
  another dataset or version). It does not run your RAG system or call the judge.
- `GoldenDataset.from_jsonl(path, name=..., version=...)` loads a dataset with one
  case per line. Errors name the line that failed.
- `StateAdapter` turns the output of an existing pipeline (a LangGraph state, an
  `ai-rag-common-framework` response, or any mapping or object) into a
  `RAGResponse`, with no extra dependency. `wrap` and `awrap` make a pipeline that
  `evaluate` and `aevaluate` accept, and record its latency. A missing field or a
  document without an id is an error, so it cannot pass as a zero score.
- [User guides](docs/README.md): quickstart, golden datasets, quality gates in CI,
  LangGraph, `ai-rag-common-framework` and custom metrics.
- Runnable custom metrics example.
- Runnable LangGraph and `ai-rag-common-framework` examples. CI runs them against the
  latest release of each package.
- `evaluate` and `aevaluate` accept `continue_on_error=True`. A case that raises is
  recorded in the new `CaseEvaluation.error` and listed in
  `EvaluationReport.failed_case_ids`, and the run goes on.
- `evaluate_gates(max_failed_cases=...)` and `rag-regress check --max-failed-cases`.
  The default is 0, so a report with failed cases does not pass by accident.
- `Evaluator(judge_retries=...)` repeats a judge metric after a provider error or a
  reply that cannot be parsed, with growing waits.
- `OpenAIJudge` and `AnthropicJudge` accept `timeout` and `max_retries` for the SDK
  client. `OpenAIJudge(temperature=None)` leaves the parameter out.
- Report metadata: `p50_latency_ms`, `p95_latency_ms`, `judge_calls`, and
  `judge_input_tokens` and `judge_output_tokens` for judges that expose `JudgeUsage`.
- Reports record `judge_model` and `judge_prompt_version`. Gates show a warning when
  they differ from the baseline, or when the baseline has failed cases
  (`RegressionReport.warnings`). Warnings do not fail the check.
- [Reports and baselines guide](docs/reports.md) with the compatibility rules of the
  report format.
- `compare_reports` and `rag-regress compare A.json B.json` show runs side by side, for
  example two chunk sizes or two models, as a Markdown table or JSON.
- `RegressionReport.to_markdown` and `rag-regress check --format markdown|json`. The
  Markdown output fits a GitHub Actions job summary.
- `judge_agreement` compares a judge metric with human labels: agreement, Cohen's kappa,
  bias, and the cases where they differ. See the
  [judge validation guide](docs/judge-validation.md).
- [Public API and stability](docs/api.md): what is public, what each kind of release can
  change, and how long deprecated features stay.
- Python 3.14 is supported. CI also covers Windows, macOS, and the oldest and newest
  supported versions of each dependency. See [compatibility](docs/compatibility.md).

### Changed

- **Breaking:** the validation and baseline checks described above.
- `max_concurrency` and the minimum provider versions, as described above.
- A pipeline that returns something other than a `RAGResponse` raises a `TypeError`
  that says so, and `evaluate` says to use `aevaluate` when the pipeline is async.
- `evaluate` scores each case right after its pipeline call, as `aevaluate` does. It
  used to run the pipeline for every case first.

### Fixed

- When a case fails in `aevaluate`, or the call is cancelled, the other cases are
  cancelled and awaited. They used to keep calling the pipeline and the judge.
- README links work on PyPI.
- Quality gates no longer fail because of floating-point rounding when a score
  drops by exactly `max_regression` (for example 0.90 to 0.85 with an allowed drop
  of 0.05) or an average equals `min_score`.
- `evaluate_gates` raises `ValueError` when a report contains a NaN or infinite
  score. NaN used to pass every gate.

## [0.4.0] - 2026-12-16

### Added

- Custom metrics API (`rag_evaluation.extensions`): the `Metric` and `AsyncMetric`
  protocols and the `CallableMetric` adapter. Pass them to
  `Evaluator(metrics=[...])` to score every case with your own logic. Custom
  metrics appear in the report summary, per-case metrics and quality gates next to
  the built-in ones. A metric returns a number in `[0, 1]`, a `MetricResult`, or
  `None` to skip a case. `evaluate` calls `score`; `aevaluate` prefers `ascore`
  and runs a sync `score` in a worker thread.
- Names are validated up front: they must be non-empty, unique and must not reuse a
  built-in metric name (`recall@k`, `precision@k`, `ndcg@k`, `mrr`, `faithfulness`,
  `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`).
  Invalid return values fail with an error that names the metric.

### Changed

- `Evaluator.evaluate` raises `TypeError` if a configured custom metric only
  implements `ascore`; use `aevaluate` instead. Without custom metrics, behaviour is
  unchanged.

## [0.3.0] - 2026-12-15

### Fixed

- `AnthropicJudge()` works again without an explicit model. Its default was
  `claude-3-5-haiku-latest`, which Anthropic retired, so every call failed. The
  default is now `claude-haiku-5-5`.
- `AnthropicJudge` no longer sends `temperature=0.0` on every request, which
  current Claude models reject. `temperature` is only sent when you set it.

### Security

- Judge prompts now fence untrusted text. Answers, contexts, queries and
  reference answers are each wrapped in their own tag, look-alike tags inside
  them are escaped, and the judge is told to treat that text as data. This makes
  it much harder for a generated answer to talk the judge into a higher score.

### Added

- `EvaluationReport.schema_version` and `REPORT_SCHEMA_VERSION` (currently `1`).
  Reports saved by earlier releases load as version 1. A report written by a
  newer, incompatible release is rejected with a clear error instead of
  producing wrong regression results.
- `CHANGELOG.md`, `SECURITY.md` and `CONTRIBUTING.md`.

### Changed

- `AnthropicJudge` defaults: `model="claude-haiku-5-5"`, `max_tokens=4096`
  (was 512, which leaves too little room for built-in reasoning on current
  models), `temperature=None`. **Upgrade note:** to keep the previous sampling
  behavior on a model that accepts it, pass `temperature=0.0` explicitly.
- The exact wording of the built-in judge prompts changed. Scores from 0.3.0
  may differ slightly from 0.2.x for the same inputs, so refresh saved baselines
  if a gate starts failing right after upgrading.
- README: the description no longer promises "reproducible benchmarks", which
  were never a feature. New sections cover judges, saved baselines and security.

## [0.2.2] - 2026-12-15

First PyPI release with async evaluation and reference-based metrics. The
features below were tagged as 0.2.0 and 0.2.1, but those versions never reached
PyPI because of a packaging version mismatch.

### Added

- `AsyncLLMJudge` protocol, `acomplete()` on `OpenAIJudge`, `AnthropicJudge` and
  `CallableJudge`, and `Evaluator.aevaluate()` with bounded concurrency
  (`max_concurrency`).
- Reference-based metrics, scored automatically for cases with a
  `reference_answer`: `answer_correctness`, `context_precision` and
  `context_recall`, each with an async variant. New helpers `average_precision`
  and `parse_judge_verdicts`.
- `Evaluator(include_reference_metrics=...)` to turn the reference-based metrics
  off.

### Fixed

- The release workflow now fails when the release tag does not match the
  package version, and a test keeps `__version__` in line with `pyproject.toml`.

## [0.2.1] - 2026-12-15 [not published to PyPI]

Tagged on GitHub only. Superseded by 0.2.2.

## [0.2.0] - 2026-12-15 [not published to PyPI]

Tagged on GitHub only. Superseded by 0.2.2.

## [0.1.0] - 2026-12-02

### Added

- Pydantic v2 models: `DatasetCase`, `GoldenDataset` (JSON and YAML),
  `RAGResponse`, `MetricResult`, `CaseEvaluation`, `EvaluationReport`.
- Deterministic retrieval metrics: Recall@K, Precision@K, MRR and NDCG@K.
- `LLMJudge` protocol with `CallableJudge`, `OpenAIJudge` and `AnthropicJudge`,
  and the `faithfulness` and `answer_relevancy` metrics.
- `Evaluator` and quality gates (`QualityGate`, `evaluate_gates`) with baseline
  regression checks.

[Unreleased]: https://github.com/buhozurdo/rag-evaluation-framework/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/buhozurdo/rag-evaluation-framework/compare/v0.4.0...v1.0.0
[0.4.0]: https://github.com/buhozurdo/rag-evaluation-framework/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/buhozurdo/rag-evaluation-framework/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/buhozurdo/rag-evaluation-framework/compare/v0.1.0...v0.2.2
[0.2.1]: https://github.com/buhozurdo/rag-evaluation-framework/releases/tag/v0.2.1
[0.2.0]: https://github.com/buhozurdo/rag-evaluation-framework/releases/tag/v0.2.0
[0.1.0]: https://github.com/buhozurdo/rag-evaluation-framework/releases/tag/v0.1.0
