"""Failed cases, judge retries, latency percentiles and judge usage."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_evaluation import (
    AnthropicJudge,
    CallableJudge,
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    JudgeUsage,
    OpenAIJudge,
    QualityGate,
    RAGResponse,
    evaluate_gates,
)
from rag_evaluation import _judging as judging
from rag_evaluation.cli import main

VERDICT = '{"score": 1.0, "reason": "ok"}'
GATE = QualityGate(metric="mrr", min_score=0.5)

Run = Callable[..., EvaluationReport]


def _run_sync(evaluator: Evaluator, *args: Any, **kwargs: Any) -> EvaluationReport:
    return evaluator.evaluate(*args, **kwargs)


def _run_async(evaluator: Evaluator, *args: Any, **kwargs: Any) -> EvaluationReport:
    return asyncio.run(evaluator.aevaluate(*args, **kwargs))


both = pytest.mark.parametrize("run", [_run_sync, _run_async], ids=["sync", "async"])


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits between retries instead of sleeping."""
    recorded: list[float] = []

    async def asleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(judging, "time", SimpleNamespace(sleep=recorded.append))
    monkeypatch.setattr(judging.asyncio, "sleep", asleep)
    return recorded


def _dataset(size: int = 3) -> GoldenDataset:
    return GoldenDataset(
        name="d",
        cases=[DatasetCase(id=f"c{i}", query="q", expected_doc_ids=["x"]) for i in range(size)],
    )


def _pipeline(case: DatasetCase) -> RAGResponse:
    if case.id == "c1":
        raise ConnectionError("search is down")
    return RAGResponse(case_id=case.id, retrieved_doc_ids=["x"], contexts=["x"], answer="a")


@both
def test_errors_stop_the_run_by_default(run: Run) -> None:
    with pytest.raises(ConnectionError):
        run(Evaluator(), _dataset(), _pipeline)


@both
def test_continue_on_error_records_the_failed_case(run: Run, tmp_path: Path) -> None:
    report = run(Evaluator(), _dataset(), _pipeline, continue_on_error=True)
    assert report.failed_case_ids == ["c1"]
    assert report.cases[1].error == "ConnectionError: search is down"
    assert report.cases[1].metrics == {}
    assert report.summary["mrr"] == 1.0
    assert EvaluationReport.from_json(report.to_json(tmp_path / "r.json")) == report


@both
def test_continue_on_error_covers_the_judge(run: Run) -> None:
    judge = CallableJudge(lambda _prompt: "not json")
    responses = [_pipeline(case) for case in _dataset(1).cases]
    report = run(Evaluator(judge=judge), _dataset(1), responses, continue_on_error=True)
    assert "did not contain valid JSON" in str(report.cases[0].error)


def test_gates_fail_when_too_many_cases_failed() -> None:
    report = Evaluator().evaluate(_dataset(), _pipeline, continue_on_error=True)
    strict = evaluate_gates(report, [GATE])
    assert strict.gates[0].passed
    assert not strict.passed
    assert "1 of 3 cases could not be evaluated (allowed: 0): c1" in strict.summary_text()
    assert evaluate_gates(report, [GATE], max_failed_cases=1).passed
    with pytest.raises(ValueError, match="max_failed_cases must be an integer >= 0"):
        evaluate_gates(report, [GATE], max_failed_cases=-1)


def test_cli_limits_failed_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = Evaluator().evaluate(_dataset(), _pipeline, continue_on_error=True)
    path = str(report.to_json(tmp_path / "report.json"))
    gates = tmp_path / "gates.toml"
    gates.write_text("[gates]\nmrr = { min_score = 0.5 }\n", encoding="utf-8")
    arguments = ["check", path, "--gates", str(gates)]
    assert main(arguments) == 1
    assert "could not be evaluated" in capsys.readouterr().out
    assert main([*arguments, "--max-failed-cases", "1"]) == 0
    assert main([*arguments, "--max-failed-cases", "-1"]) == 2


@both
def test_judge_retries_recover_from_a_bad_reply(run: Run, waits: list[float]) -> None:
    replies = iter(["oops", "{}", VERDICT, VERDICT])
    report = run(
        Evaluator(judge=CallableJudge(lambda _prompt: next(replies)), judge_retries=2),
        _dataset(1),
        _pipeline,
        **({"max_concurrency": 1} if run is _run_async else {}),
    )
    assert report.summary["faithfulness"] == 1.0
    assert report.metadata["judge_calls"] == 4
    assert len(waits) == 2


def test_waits_grow_and_are_capped() -> None:
    assert 0.5 <= judging._backoff(0) <= 1.0
    assert 2.0 <= judging._backoff(2) <= 4.0
    assert judging._backoff(50) <= 30.0


@both
def test_retries_give_up_with_the_last_error(run: Run, waits: list[float]) -> None:
    judge = CallableJudge(lambda _prompt: "oops")
    with pytest.raises(ValueError, match="valid JSON"):
        run(Evaluator(judge=judge, judge_retries=1), _dataset(1), _pipeline)
    assert waits


def test_judge_retries_must_be_a_whole_number() -> None:
    with pytest.raises(ValueError, match="judge_retries must be an integer >= 0"):
        Evaluator(judge_retries=-1)


def test_latency_percentiles() -> None:
    responses = [RAGResponse(case_id=f"c{i}", latency_ms=(i + 1) * 100) for i in range(5)]
    metadata = Evaluator().evaluate(_dataset(5), responses).metadata
    assert metadata["avg_latency_ms"] == 300
    assert metadata["p50_latency_ms"] == 300
    assert metadata["p95_latency_ms"] == pytest.approx(480)

    single = Evaluator().evaluate(_dataset(1), responses[:1]).metadata
    assert single["p50_latency_ms"] == single["p95_latency_ms"] == 100


def test_no_judge_metadata_without_a_judge() -> None:
    assert Evaluator().evaluate(_dataset(1), _pipeline).metadata == {}


def _openai_client(*, asynchronous: bool, usage: Any) -> Any:
    message = SimpleNamespace(content=VERDICT)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    async def acreate(**_kwargs: Any) -> Any:
        return response

    create = acreate if asynchronous else lambda **_kwargs: response
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@both
def test_report_counts_only_the_tokens_of_its_run(run: Run) -> None:
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=7)
    judge = OpenAIJudge(
        client=_openai_client(asynchronous=False, usage=usage),
        async_client=_openai_client(asynchronous=True, usage=usage),
    )
    judge.complete("warm up")
    metadata = run(Evaluator(judge=judge), _dataset(1), _pipeline).metadata
    assert metadata["judge_calls"] == 2
    assert metadata["judge_input_tokens"] == 200
    assert metadata["judge_output_tokens"] == 14
    assert judge.usage == JudgeUsage(300, 21)


def test_anthropic_judge_counts_tokens() -> None:
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=VERDICT)],
        usage=SimpleNamespace(input_tokens=5, output_tokens=2),
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_kwargs: response))
    judge = AnthropicJudge(client=client)
    judge.complete("p")
    assert judge.usage == JudgeUsage(5, 2)


@pytest.mark.parametrize("judge_class", [OpenAIJudge, AnthropicJudge])
def test_client_options_are_for_clients_the_judge_creates(judge_class: Any) -> None:
    with pytest.raises(ValueError, match="Set timeout on your own client"):
        judge_class(client=SimpleNamespace(), timeout=5)


def test_openai_temperature_can_be_left_out() -> None:
    judge = OpenAIJudge("some-model", client=SimpleNamespace(), temperature=None)
    assert "temperature" not in judge._request("p")
