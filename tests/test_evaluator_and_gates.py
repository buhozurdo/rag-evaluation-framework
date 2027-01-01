"""Tests for Evaluator orchestration and CI/CD quality gates."""

from __future__ import annotations

import asyncio

import pytest

from rag_evaluation.evaluator import Evaluator
from rag_evaluation.gates import QualityGate, evaluate_gates
from rag_evaluation.llm import CallableJudge
from rag_evaluation.models import DatasetCase, EvaluationReport, GoldenDataset, RAGResponse


def _sample_dataset() -> GoldenDataset:
    return GoldenDataset(
        name="rag-smoke",
        version="0.1.0",
        cases=[
            DatasetCase(
                id="q1",
                query="What is the SLA?",
                expected_doc_ids=["doc-sla"],
            ),
            DatasetCase(
                id="q2",
                query="How to rotate keys?",
                relevance_scores={"doc-keys": 2.0, "doc-iam": 1.0},
            ),
        ],
    )


def test_evaluator_with_responses_and_judge() -> None:
    dataset = _sample_dataset()
    responses = [
        RAGResponse(
            case_id="q1",
            retrieved_doc_ids=["doc-sla", "doc-other"],
            contexts=["The uptime SLA is 99.9%."],
            answer="The SLA is 99.9%.",
            latency_ms=120.0,
        ),
        RAGResponse(
            case_id="q2",
            retrieved_doc_ids=["doc-keys", "doc-iam"],
            contexts=["Rotate API keys in Settings."],
            answer="Rotate keys in Settings.",
            latency_ms=80.0,
        ),
    ]
    judge = CallableJudge(lambda _prompt: '{"score": 0.95, "reason": "ok"}')
    evaluator = Evaluator(k_values=(2,), judge=judge)
    report = evaluator.evaluate(dataset, responses, run_id="run-1")

    assert report.run_id == "run-1"
    assert report.summary["recall@2"] == pytest.approx(1.0)
    assert report.summary["precision@2"] == pytest.approx(0.75)
    assert report.summary["ndcg@2"] == pytest.approx(1.0)
    assert report.summary["mrr"] == pytest.approx(1.0)
    assert report.summary["faithfulness"] == pytest.approx(0.95)
    assert report.summary["answer_relevancy"] == pytest.approx(0.95)
    assert report.metadata["avg_latency_ms"] == pytest.approx(100.0)


def test_evaluator_with_pipeline_callable_and_validation_errors() -> None:
    dataset = _sample_dataset()

    def pipeline(case: DatasetCase) -> RAGResponse:
        return RAGResponse(case_id=case.id, retrieved_doc_ids=["doc-sla"])

    report = Evaluator(k_values=(1,)).evaluate(dataset, pipeline)
    assert report.summary["recall@1"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="Missing responses"):
        Evaluator().evaluate(dataset, [RAGResponse(case_id="q1")])

    with pytest.raises(ValueError, match="Duplicate response"):
        Evaluator().evaluate(
            dataset,
            [RAGResponse(case_id="q1"), RAGResponse(case_id="q1")],
        )


def test_quality_gates_pass_and_detect_regressions() -> None:
    dataset = _sample_dataset()
    baseline_responses = [
        RAGResponse(case_id="q1", retrieved_doc_ids=["doc-sla"]),
        RAGResponse(case_id="q2", retrieved_doc_ids=["doc-keys", "doc-iam"]),
    ]
    degraded_responses = [
        RAGResponse(case_id="q1", retrieved_doc_ids=["doc-none"]),
        RAGResponse(case_id="q2", retrieved_doc_ids=["doc-iam"]),
    ]

    evaluator = Evaluator(k_values=(2,))
    baseline = evaluator.evaluate(dataset, baseline_responses, run_id="base")
    degraded = evaluator.evaluate(dataset, degraded_responses, run_id="curr")

    gates = [
        QualityGate(metric="recall@2", min_score=0.8, max_regression=0.05),
        QualityGate(metric="mrr", min_score=0.5),
    ]

    passing = evaluate_gates(baseline, gates, baseline=baseline)
    assert passing.passed is True
    assert "PASSED" in passing.summary_text()

    failing = evaluate_gates(degraded, gates, baseline=baseline)
    assert failing.passed is False
    assert "FAILED" in failing.summary_text()
    assert failing.deltas["recall@2"] < 0
    assert len(failing.gates[0].reasons) == 2

    missing_baseline = evaluate_gates(baseline, gates)
    assert missing_baseline.passed is False
    assert "Baseline report required" in missing_baseline.gates[0].reasons[0]

    missing_metric = evaluate_gates(
        baseline,
        [QualityGate(metric="faithfulness", min_score=0.8, max_regression=0.05)],
        baseline=baseline,
    )
    assert missing_metric.passed is False
    assert "missing from current" in missing_metric.gates[0].reasons[0]

    empty_baseline = baseline.model_copy(update={"summary": {"mrr": 1.0}})
    missing_in_baseline = evaluate_gates(
        baseline,
        [QualityGate(metric="recall@2", max_regression=0.05)],
        baseline=empty_baseline,
    )
    assert missing_in_baseline.passed is False
    assert "missing from baseline" in missing_in_baseline.gates[0].reasons[0]


def test_quality_gate_and_evaluator_validation() -> None:
    with pytest.raises(ValueError, match="must define min_score or max_regression"):
        QualityGate(metric="mrr")

    with pytest.raises(ValueError, match="positive integer"):
        Evaluator(k_values=(0,))
    with pytest.raises(ValueError, match="at least one"):
        Evaluator(k_values=())

    dataset = _sample_dataset()
    with pytest.raises(ValueError, match="expected 'q1'"):
        Evaluator().evaluate(dataset, lambda _case: RAGResponse(case_id="wrong"))


def test_async_evaluator_respects_concurrency_and_supports_sync_and_async_judges() -> None:
    async def run() -> None:
        dataset = GoldenDataset(
            name="async-smoke",
            version="0.2.0",
            cases=[
                DatasetCase(id=f"c{i}", query=f"Q{i}?", expected_doc_ids=[f"d{i}"])
                for i in range(6)
            ],
        )

        active = 0
        peak = 0

        async def async_pipeline(case: DatasetCase) -> RAGResponse:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return RAGResponse(
                case_id=case.id,
                retrieved_doc_ids=[f"d{case.id[1:]}"],
                contexts=["ctx"],
                answer="ans",
                latency_ms=10.0,
            )

        async def async_llm(_prompt: str) -> str:
            await asyncio.sleep(0.005)
            return '{"score": 0.9, "reason": "async ok"}'

        report = await Evaluator(k_values=(1,), judge=CallableJudge(async_llm)).aevaluate(
            dataset,
            async_pipeline,
            run_id="async-run",
            max_concurrency=2,
        )
        assert peak <= 2
        assert [c.case_id for c in report.cases] == [f"c{i}" for i in range(6)]
        assert report.summary["recall@1"] == pytest.approx(1.0)
        assert report.summary["faithfulness"] == pytest.approx(0.9)
        assert report.summary["answer_relevancy"] == pytest.approx(0.9)
        assert report.metadata["avg_latency_ms"] == pytest.approx(10.0)

        class SyncOnlyJudge:
            def complete(self, _prompt: str) -> str:
                return '{"score": 0.75, "reason": "sync fallback"}'

        responses = [
            RAGResponse(case_id=c.id, retrieved_doc_ids=["d0"], contexts=["ctx"], answer="ans")
            for c in dataset.cases
        ]
        fallback_report = await Evaluator(k_values=(1,), judge=SyncOnlyJudge()).aevaluate(
            dataset, responses
        )
        assert fallback_report.summary["faithfulness"] == pytest.approx(0.75)

        class AsyncOnlyJudge:
            async def acomplete(self, _prompt: str) -> str:
                return '{"score": 0.8}'

        with pytest.raises(TypeError, match="aevaluate"):
            Evaluator(judge=AsyncOnlyJudge()).evaluate(dataset, responses)

        with pytest.raises(ValueError, match="max_concurrency"):
            await Evaluator().aevaluate(dataset, responses, max_concurrency=0)

        with pytest.raises(ValueError, match="expected 'c0'"):
            await Evaluator().aevaluate(dataset, lambda _case: RAGResponse(case_id="bad"))

    asyncio.run(run())


def _reference_dataset() -> GoldenDataset:
    return GoldenDataset(
        name="rag-reference",
        version="0.2.0",
        cases=[
            DatasetCase(
                id="r1",
                query="What is the SLA?",
                expected_doc_ids=["doc-sla"],
                reference_answer="The uptime SLA is 99.9%.",
            ),
            DatasetCase(id="r2", query="Who is on call?", expected_doc_ids=["doc-oncall"]),
            DatasetCase(
                id="r3",
                query="Where are keys rotated?",
                expected_doc_ids=["doc-keys"],
                reference_answer="   ",
            ),
        ],
    )


def _reference_responses() -> list[RAGResponse]:
    return [
        RAGResponse(
            case_id=case_id,
            retrieved_doc_ids=[doc_id],
            contexts=["noise", "The uptime SLA is 99.9%."],
            answer="The SLA is 99.9%.",
        )
        for case_id, doc_id in (("r1", "doc-sla"), ("r2", "doc-oncall"), ("r3", "doc-keys"))
    ]


def _reference_judge_reply(prompt: str) -> str:
    if "context precision" in prompt:
        return '{"verdicts": [0, 1], "reason": "second is useful"}'
    if "context recall" in prompt:
        return '{"score": 1.0, "reason": "all claims supported"}'
    if "answer correctness" in prompt:
        return '{"score": 0.8, "reason": "mostly correct"}'
    return '{"score": 0.9, "reason": "ok"}'


REFERENCE_METRICS = ("answer_correctness", "context_precision", "context_recall")


def test_evaluator_scores_reference_metrics_only_for_cases_with_reference() -> None:
    evaluator = Evaluator(k_values=(1,), judge=CallableJudge(_reference_judge_reply))
    report = evaluator.evaluate(_reference_dataset(), _reference_responses())

    by_id = {case.case_id: case for case in report.cases}
    assert by_id["r1"].metrics["answer_correctness"] == pytest.approx(0.8)
    assert by_id["r1"].metrics["context_precision"] == pytest.approx(0.5)
    assert by_id["r1"].metrics["context_recall"] == pytest.approx(1.0)
    assert by_id["r1"].details["context_precision_reason"] == "second is useful"
    for case_id in ("r2", "r3"):
        assert not set(REFERENCE_METRICS) & set(by_id[case_id].metrics)
        assert by_id[case_id].metrics["faithfulness"] == pytest.approx(0.9)

    # Summary averages each metric only over the cases that produced it.
    assert report.summary["answer_correctness"] == pytest.approx(0.8)
    assert report.summary["faithfulness"] == pytest.approx(0.9)

    disabled = Evaluator(
        k_values=(1,),
        judge=CallableJudge(_reference_judge_reply),
        include_reference_metrics=False,
    ).evaluate(_reference_dataset(), _reference_responses())
    assert not set(REFERENCE_METRICS) & set(disabled.summary)


def test_async_evaluator_scores_reference_metrics_with_async_and_sync_judges() -> None:
    async def run() -> None:
        calls = 0

        async def async_llm(prompt: str) -> str:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0)
            return _reference_judge_reply(prompt)

        report = await Evaluator(k_values=(1,), judge=CallableJudge(async_llm)).aevaluate(
            _reference_dataset(), _reference_responses()
        )
        assert report.summary["answer_correctness"] == pytest.approx(0.8)
        assert report.summary["context_precision"] == pytest.approx(0.5)
        assert report.summary["context_recall"] == pytest.approx(1.0)
        # 2 base metrics x 3 cases + 3 reference metrics for the single referenced case.
        assert calls == 9

        class SyncOnlyJudge:
            def complete(self, prompt: str) -> str:
                return _reference_judge_reply(prompt)

        fallback = await Evaluator(k_values=(1,), judge=SyncOnlyJudge()).aevaluate(
            _reference_dataset(), _reference_responses()
        )
        assert fallback.summary["context_recall"] == pytest.approx(1.0)
        assert fallback.cases[0].details["answer_correctness_reason"] == "mostly correct"

    asyncio.run(run())


def test_public_api_exports_reference_metrics() -> None:
    import rag_evaluation

    for name in (*REFERENCE_METRICS, "aanswer_correctness", "acontext_precision",
                 "acontext_recall", "average_precision"):
        assert name in rag_evaluation.__all__
        assert callable(getattr(rag_evaluation, name))


def test_evaluator_optional_retrieval_metrics_and_cases_without_relevance() -> None:
    dataset = GoldenDataset(
        name="toggles",
        cases=[
            DatasetCase(id="a", query="A?", expected_doc_ids=["d1"]),
            DatasetCase(id="b", query="B?"),
        ],
    )
    responses = [
        RAGResponse(case_id="a", retrieved_doc_ids=["d1"]),
        RAGResponse(case_id="b", retrieved_doc_ids=["d2"]),
    ]
    evaluator = Evaluator(k_values=(1,), include_mrr=False, include_ndcg=False)

    report = evaluator.evaluate(dataset, responses)
    assert set(report.summary) == {"recall@1", "precision@1"}
    assert report.cases[1].metrics == {}
    assert "avg_latency_ms" not in report.metadata

    async_report = asyncio.run(evaluator.aevaluate(dataset, responses))
    assert async_report.summary == report.summary
    assert "latency_ms" not in async_report.cases[0].details


def _report(
    score: float, *, name: str = "docs", version: str = "1.0.0"
) -> EvaluationReport:
    return EvaluationReport(
        dataset_name=name, dataset_version=version, run_id="r", summary={"mrr": score}
    )


@pytest.mark.parametrize(
    ("baseline", "current", "allowed"),
    [(0.90, 0.85, 0.05), (0.80, 0.70, 0.10), (1.0, 0.98, 0.02), (0.85, 0.80, 0.05)],
)
def test_drop_equal_to_max_regression_passes(
    baseline: float, current: float, allowed: float
) -> None:
    gate = QualityGate(metric="mrr", max_regression=allowed)
    result = evaluate_gates(_report(current), [gate], baseline=_report(baseline))
    assert result.passed, result.summary_text()


def test_drop_just_over_max_regression_fails() -> None:
    gate = QualityGate(metric="mrr", max_regression=0.05)
    result = evaluate_gates(_report(0.8499), [gate], baseline=_report(0.90))
    assert not result.passed


def test_average_equal_to_min_score_passes() -> None:
    average = sum([0.7, 0.7, 0.7]) / 3
    assert average < 0.7  # floating-point noise from averaging, not a lower score
    gate = QualityGate(metric="mrr", min_score=0.7)
    assert evaluate_gates(_report(average), [gate]).passed
    assert not evaluate_gates(_report(0.6999), [gate]).passed


@pytest.mark.parametrize(
    "baseline",
    [_report(0.9, name="other-docs"), _report(0.9, version="2.0.0")],
    ids=["other-name", "other-version"],
)
def test_baseline_from_another_dataset_or_version_is_rejected(
    baseline: EvaluationReport,
) -> None:
    gate = QualityGate(metric="mrr", min_score=0.5)
    with pytest.raises(ValueError, match="Baseline was built from dataset") as excinfo:
        evaluate_gates(_report(0.9), [gate], baseline=baseline)
    message = str(excinfo.value)
    assert f"'{baseline.dataset_name}' version '{baseline.dataset_version}'" in message
    assert "'docs' version '1.0.0'" in message


@pytest.mark.parametrize("score", [float("nan"), float("inf")])
@pytest.mark.parametrize("broken", ["current", "baseline"])
def test_non_finite_scores_are_rejected(score: float, broken: str) -> None:
    reports = {"current": _report(0.9), "baseline": _report(0.9)}
    reports[broken].summary["mrr"] = score  # Assigning after creation skips validation.
    gate = QualityGate(metric="mrr", min_score=0.8, max_regression=0.05)
    with pytest.raises(ValueError, match=f"'mrr' in the {broken} report is not a finite"):
        evaluate_gates(reports["current"], [gate], baseline=reports["baseline"])
