# Contributing

Thanks for helping improve RAG Evaluation Framework. Bug reports, feature ideas
and pull requests are all welcome.

## Development setup

You need Python 3.11 or newer.

```bash
git clone https://github.com/buhozurdo/rag-evaluation-framework.git
cd rag-evaluation-framework
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,yaml]"
```

## Checks

CI runs these on Python 3.11 to 3.14, and on Linux, Windows and macOS. Please run them before opening a
pull request:

```bash
ruff check src tests examples integration_tests scripts
mypy src
python -m pytest tests/ --cov=rag_evaluation --cov-branch
```

The integration tests run against real packages that are not part of the `dev` extra.
They need no API keys:

```bash
pip install langgraph ai-rag-common-framework openai anthropic
python -m pytest integration_tests
```

The code base is fully typed (`mypy --strict`) and keeps branch coverage close
to 100%, so please add tests with every change. Tests must not call real LLM
APIs: use `CallableJudge` or a fake client.

## Pull requests

- Keep each pull request focused on one change, and branch from `main`.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
  messages, for example `fix(metrics): ...` or `feat(evaluator): ...`.
- Add an entry under a new or unreleased version in `CHANGELOG.md` for any
  change users will notice, and call out breaking changes.
- [docs/api.md](docs/api.md) says what is public and what each release can change. If you
  change the public API, add the name there and run `python tests/test_public_api.py` to
  update the recorded contract. A breaking change needs an upgrade note.

## Releases

1. Pick the version with the table in [docs/api.md](docs/api.md#what-each-release-can-change).
2. In a pull request, set `__version__` in `src/rag_evaluation/__init__.py`. It is the
   only place that holds the version. Give the changelog section its version and date.
3. Merge it to `main` and wait for CI.
4. Publish a GitHub release on that commit with the tag `vX.Y.Z`.

The release workflow then checks the tag and the changelog, runs the tests, installs the
built packages in a clean environment, and only then publishes to PyPI. A version cannot be
uploaded to PyPI twice. If a release is broken, yank it there and publish a new patch.

## Security

Please report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).
