"""Measure how well a judge metric agrees with human labels."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel

from rag_evaluation._validation import unit_number
from rag_evaluation.models import EvaluationReport


class JudgeAgreement(BaseModel):
    """Agreement between a judge metric and human labels on the same cases.

    A score passes when it is at or above ``threshold``. ``agreement`` is the share of
    cases where the judge and the human both pass or both fail. ``kappa`` (Cohen's kappa)
    corrects that share for chance: 1 is perfect and 0 is no better than chance. It is
    ``None`` when the judge and the human gave every case the same verdict, because
    chance alone would explain it.

    ``false_passes`` lists the cases the judge passed and the human failed, the dangerous
    kind for a quality gate. ``false_failures`` lists the opposite. ``bias`` is the average
    of judge minus human, so a positive value means the judge is too generous.
    """

    metric: str
    threshold: float
    cases: int
    agreement: float
    kappa: float | None
    mean_absolute_error: float
    bias: float
    false_passes: list[str]
    false_failures: list[str]


def judge_agreement(
    report: EvaluationReport,
    metric: str,
    labels: Mapping[str, float],
    *,
    threshold: float = 0.5,
) -> JudgeAgreement:
    """Compare ``metric`` in ``report`` with human ``labels``, given as ``{case_id: score}``.

    Labels go from 0 to 1, so 0 and 1 work for a plain fail or pass. Cases without a label
    are ignored. Raises ``ValueError`` if there are no labels, or if a labelled case has no
    score for ``metric``.
    """
    threshold = unit_number(threshold, "threshold")
    if not labels:
        raise ValueError("judge_agreement needs at least one label.")
    scores = {case.case_id: case.metrics[metric] for case in report.cases if metric in case.metrics}
    missing = [case_id for case_id in labels if case_id not in scores]
    if missing:
        raise ValueError(f"No '{metric}' score for labelled cases: {', '.join(missing)}")

    human = {case_id: unit_number(label, f"Label '{case_id}'") for case_id, label in labels.items()}
    total = len(human)
    differences = [scores[case_id] - label for case_id, label in human.items()]
    false_passes = [c for c, label in human.items() if scores[c] >= threshold > label]
    false_failures = [c for c, label in human.items() if label >= threshold > scores[c]]

    agreement = 1 - (len(false_passes) + len(false_failures)) / total
    judge_rate = sum(scores[c] >= threshold for c in human) / total
    human_rate = sum(label >= threshold for label in human.values()) / total
    chance = judge_rate * human_rate + (1 - judge_rate) * (1 - human_rate)
    return JudgeAgreement(
        metric=metric,
        threshold=threshold,
        cases=total,
        agreement=agreement,
        kappa=None if chance == 1 else (agreement - chance) / (1 - chance),
        mean_absolute_error=sum(map(abs, differences)) / total,
        bias=sum(differences) / total,
        false_passes=false_passes,
        false_failures=false_failures,
    )
