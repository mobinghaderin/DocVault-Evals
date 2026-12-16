"""Agreement between annotators, and between annotators and the judge."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from docvault_evals.stats import cohen_kappa, fleiss_kappa


def inter_annotator(labels: dict[str, dict[str, bool]]) -> dict[str, Any]:
    """`labels` = item -> annotator -> label (one criterion)."""
    annotators = sorted({a for per in labels.values() for a in per})
    pairs: dict[str, Any] = {}
    for x, y in combinations(annotators, 2):
        shared = [i for i, per in labels.items() if x in per and y in per]
        if len(shared) >= 2:
            a = [labels[i][x] for i in shared]
            b = [labels[i][y] for i in shared]
            pairs[f"{x}~{y}"] = {
                "items": len(shared),
                "percent_agreement": round(
                    sum(p == q for p, q in zip(a, b, strict=True)) / len(a), 4
                ),
                "cohen_kappa": round(cohen_kappa(a, b), 4),
            }
    full = [list(per.values()) for per in labels.values() if len(per) == len(annotators)]
    out: dict[str, Any] = {"annotators": annotators, "pairs": pairs}
    if len(annotators) >= 2 and len(full) >= 2:
        out["fleiss_kappa"] = round(fleiss_kappa(full), 4)
    return out


def consensus(labels: dict[str, dict[str, bool]]) -> dict[str, bool]:
    """Majority label per item; ties (even split) are left out for adjudication."""
    out: dict[str, bool] = {}
    for item, per in labels.items():
        yes = sum(per.values())
        if yes * 2 != len(per):
            out[item] = yes * 2 > len(per)
    return out


def judge_vs_human(human: dict[str, bool], judge: dict[str, bool]) -> dict[str, Any]:
    shared = sorted(set(human) & set(judge))
    if len(shared) < 2:
        return {"items": len(shared)}
    h = [human[i] for i in shared]
    j = [judge[i] for i in shared]
    false_pass = sum(1 for a, b in zip(h, j, strict=True) if not a and b)
    return {
        "items": len(shared),
        "percent_agreement": round(sum(a == b for a, b in zip(h, j, strict=True)) / len(h), 4),
        "cohen_kappa": round(cohen_kappa(h, j), 4),
        "judge_false_passes": false_pass,
    }
