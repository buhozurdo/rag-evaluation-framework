# Public API and stability

From version 1.0.0 the package follows [Semantic Versioning](https://semver.org/). This
page says what that covers.

## What is public

Everything you can import from `rag_evaluation` or `rag_evaluation.metrics`, as listed
below. The docstrings have the details.

**Data:** `DatasetCase`, `GoldenDataset`, `RAGResponse`, `MetricResult`, `CaseEvaluation`,
`EvaluationReport`, `REPORT_SCHEMA_VERSION`.

**Running evaluations:** `Evaluator`, `StateAdapter`.

**Gates and comparisons:** `QualityGate`, `evaluate_gates`, `RegressionReport`,
`GateResult`, `compare_reports`, `RunComparison`.

**Judges:** the protocols `LLMJudge` and `AsyncLLMJudge`, the adapters `CallableJudge`,
`OpenAIJudge` and `AnthropicJudge`, `JudgeUsage`, and `judge_agreement` with its result
`JudgeAgreement`.

**Custom metrics:** the protocols `Metric` and `AsyncMetric`, and `CallableMetric`.

**Retrieval metrics:** `recall_at_k`, `precision_at_k`, `ndcg_at_k`, `mrr`,
`average_precision`.

**Judge metrics:** `faithfulness`, `answer_relevancy`, `answer_correctness`,
`context_precision`, `context_recall`, and the async versions `afaithfulness`,
`aanswer_relevancy`, `aanswer_correctness`, `acontext_precision`, `acontext_recall`.

**Helpers for judge metrics,** in `rag_evaluation.metrics`: `parse_judge_json` and
`parse_judge_verdicts`.

**Version:** `__version__`.

These are part of the contract too:

- The metric names in reports, such as `recall@5` and `faithfulness`.
- The [report format](reports.md) and the metadata keys listed there.
- The `rag-regress` commands and options, its exit codes, and the format of `gates.toml`.

Other modules and names that start with `_` are internal and can change at any time.

## What each release can change

| Change | Patch | Minor | Major |
| --- | :---: | :---: | :---: |
| Fix a bug | Yes | Yes | Yes |
| Add a name, an optional parameter or an optional field | | Yes | Yes |
| Change the default judge model | | Yes | Yes |
| Change a built-in judge prompt | | Yes | Yes |
| Drop a Python version that no longer gets security fixes | | Yes | Yes |
| Raise the minimum version of a dependency | | Yes | Yes |
| Remove or rename something public | | | Yes |
| Make an accepted input an error | | | Yes |

A new default model or prompt can move your scores. The changelog says so, and the gates
show a warning when your baseline used another one. Name the model in your code to control
when it changes.

The wording of error messages, of the judge's reasons and of the text and Markdown output
is not part of the contract. Use exit codes, or the JSON output, in scripts. New keys can
appear in JSON, so ignore the ones you do not know.

## Deprecations

Before something public is removed:

1. A minor release marks it as deprecated. It keeps working and raises a
   `DeprecationWarning` that names the replacement. The changelog lists it.
2. It stays for the rest of that major version, and for at least six months.
3. The next major version removes it.

To find deprecated calls early, run your tests with `python -W error::DeprecationWarning`.

## Report format

Every 1.x release reads the reports of all earlier releases. The rules for the format are
in [Reports and baselines](reports.md#format-compatibility).
