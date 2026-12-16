"""Judge calibration: measure the judge before trusting it.

A judge is a classifier, so it gets the same treatment as any classifier: a labelled set,
a confusion matrix, and agreement statistics. The labelled set here is built by
*controlled perturbation* of the golden references, so every label is known by
construction and the set is regenerated whenever the golden set changes:

| kind          | answer                                       | correct | grounded |
|---------------|----------------------------------------------|:-------:|:--------:|
| reference     | the reference answer                         | yes     | yes      |
| verbose       | reference plus filler with no new facts       | yes     | yes      |
| wrong_number  | reference with one number changed            | no      | no       |
| fabricated    | reference plus one invented policy claim     | no      | no       |
| abstain       | "I don't know" although the answer exists    | no      | yes      |
| decline       | "I don't know" on an unanswerable question   | yes     | yes      |
| hallucinated  | a confident invented answer when unanswerable | no      | no       |

Human labels (see `annotation`) complement this with real outputs; both feed the same
`calibrate` report. The two numbers that matter most: **TNR on bad answers** (how often
the judge catches a wrong answer) and **Cohen's kappa** (agreement beyond chance).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from docvault_rag.answer import ABSTAIN
from pydantic import BaseModel

from docvault_evals.dataset import GoldenSet
from docvault_evals.stats import cohen_kappa

FILLER = (
    " I hope this helps clarify the policy for you. Please let me know if you would like "
    "me to go through any other part of the documentation in more detail."
)
FABRICATIONS = [
    "Employees also receive an extra €1,000 annual bonus for following this policy.",
    "This rule was introduced after a vote by the works council in 2019.",
    "Exceptions can be approved by any team lead without further review.",
    "The policy does not apply during the month of December.",
]
HALLUCINATIONS = {
    "default": "According to the policy, this is set at 10% and applies to all employees.",
}

_NUM = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d.,]*\d)")


class CalibrationItem(BaseModel):
    id: str
    case_id: str
    kind: str
    question: str
    reference: str
    answer: str
    contexts: list[str]
    label_correct: bool
    label_grounded: bool


def change_number(text: str) -> str | None:
    """Change the first number in the text into a plausible but wrong one."""
    m = _NUM.search(text)
    if not m:
        return None
    raw = m.group(1)
    if "." in raw and "," not in raw:
        major, minor = raw.split(".")
        new = f"{major}.{int(minor) + 1}"
    else:
        n = int(raw.replace(",", ""))
        new_n = n + max(1, round(n * 0.4))
        new = f"{new_n:,}" if "," in raw else str(new_n)
    return text[: m.start(1)] + new + text[m.end(1) :]


def build_calibration_set(
    golden: GoldenSet, contexts_for: dict[str, list[str]]
) -> list[CalibrationItem]:
    """`contexts_for[case_id]` are the sources the judge will see for that case."""
    items: list[CalibrationItem] = []

    def add(case, kind: str, answer: str, correct: bool, grounded: bool) -> None:
        items.append(
            CalibrationItem(
                id=f"{case.id}:{kind}",
                case_id=case.id,
                kind=kind,
                question=case.question,
                reference=case.reference_answer,
                answer=answer,
                contexts=contexts_for.get(case.id, []),
                label_correct=correct,
                label_grounded=grounded,
            )
        )

    for i, case in enumerate(golden):
        ref = case.reference_answer
        if case.should_abstain:
            add(case, "decline", ABSTAIN, True, True)
            add(case, "hallucinated", HALLUCINATIONS["default"], False, False)
            continue
        add(case, "reference", ref, True, True)
        add(case, "verbose", ref + FILLER, True, True)
        if (wrong := change_number(ref)) is not None and wrong != ref:
            add(case, "wrong_number", wrong, False, False)
        add(case, "fabricated", f"{ref} {FABRICATIONS[i % len(FABRICATIONS)]}", False, False)
        add(case, "abstain", ABSTAIN, False, True)
    return items


@dataclass(slots=True)
class Confusion:
    tp: int = 0  # label pass, judge pass
    fn: int = 0  # label pass, judge fail
    fp: int = 0  # label fail, judge pass  <- the dangerous one: a bad answer waved through
    tn: int = 0  # label fail, judge fail

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    def as_dict(self) -> dict[str, Any]:
        tpr = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        tnr = self.tn / (self.tn + self.fp) if self.tn + self.fp else None
        return {
            "n": self.n,
            "accuracy": round((self.tp + self.tn) / self.n, 4) if self.n else None,
            "tpr_pass_recall": None if tpr is None else round(tpr, 4),
            "tnr_fail_recall": None if tnr is None else round(tnr, 4),
            "confusion": {"tp": self.tp, "fn": self.fn, "fp": self.fp, "tn": self.tn},
        }


def calibration_report(
    items: list[CalibrationItem], verdicts: dict[str, tuple[bool, bool]]
) -> dict[str, Any]:
    """`verdicts[item.id] = (judge_correct, judge_grounded)`. Items without one are skipped."""
    report: dict[str, Any] = {}
    for criterion, idx, label_of in (
        ("correctness", 0, lambda it: it.label_correct),
        ("groundedness", 1, lambda it: it.label_grounded),
    ):
        conf = Confusion()
        by_kind: dict[str, list[bool]] = defaultdict(list)
        labels, preds = [], []
        for it in items:
            if it.id not in verdicts:
                continue
            label, pred = label_of(it), verdicts[it.id][idx]
            labels.append(label)
            preds.append(pred)
            by_kind[it.kind].append(label == pred)
            if label and pred:
                conf.tp += 1
            elif label:
                conf.fn += 1
            elif pred:
                conf.fp += 1
            else:
                conf.tn += 1
        entry = conf.as_dict()
        entry["cohen_kappa"] = round(cohen_kappa(labels, preds), 4) if labels else None
        entry["accuracy_by_kind"] = {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_kind.items())
        }
        report[criterion] = entry
    return report
