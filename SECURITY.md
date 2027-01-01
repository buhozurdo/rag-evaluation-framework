# Security Policy

## Supported versions

Security fixes go into the latest minor release of the current major version.
Releases before 1.0.0 are not patched; please upgrade. The
[changelog](CHANGELOG.md) has the upgrade steps.

| Version | Supported |
|---------|-----------|
| 1.x     | Latest minor release |
| < 1.0   | No        |

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub's
[private vulnerability reporting](https://github.com/buhozurdo/rag-evaluation-framework/security/advisories/new)
for this repository.

Include what you found, how to reproduce it, the affected version, and the
impact you expect. We aim to acknowledge reports within 5 business days and to
agree on a fix and disclosure timeline with you. We will credit you in the
release notes unless you prefer otherwise.

## Scope and known limitations

- **Prompt injection into LLM judges.** Answers, contexts, queries and reference
  answers are untrusted input to the judge. The built-in metrics fence that text
  and tell the judge to treat it as data, which reduces but cannot fully remove
  the risk that crafted content inflates a score. Reports of a way past these
  defenses are welcome.
- **API keys.** The OpenAI and Anthropic adapters use each SDK's own credential
  handling. This package never logs, stores or sends keys anywhere else.
- **Dataset files.** YAML datasets load with `yaml.safe_load`; do not load
  datasets from sources you do not trust with any other loader.
