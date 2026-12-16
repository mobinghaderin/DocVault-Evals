"""Probes for the three best-documented LLM-judge biases.

* **Position bias**: in pairwise comparison, preferring whichever answer comes first (or
  second). Probe: ask every pair in both orders; a consistent judge flips its verdict
  with the order. Mitigation in production: `Judge.compare_debiased`.
* **Verbosity bias**: preferring longer answers with the same content. Probe: the same
  correct answer with and without filler, graded pointwise and compared pairwise.
* **Self-preference**: rating outputs of your own model family higher. Probe: two judges
  of different families grade the same outputs from two systems; compare each judge's
  pass rate on its own family's outputs with the other judge's rate on those outputs.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from docvault_evals.judge.calibration import FILLER
from docvault_evals.judge.judges import Judge


@dataclass(slots=True)
class PairProbe:
    question: str
    reference: str
    better: str
    worse: str


async def position_bias(
    judge: Judge, probes: Sequence[PairProbe], *, concurrency: int = 2
) -> dict[str, Any]:
    """Each probe is judged as (better, worse) and as (worse, better)."""
    sem = asyncio.Semaphore(concurrency)

    async def one(p: PairProbe) -> tuple[str, str]:
        async with sem:
            first = await judge.compare(p.question, p.reference, p.better, p.worse)
            second = await judge.compare(p.question, p.reference, p.worse, p.better)
        return first.winner, second.winner

    results = await asyncio.gather(*(one(p) for p in probes))
    n = len(results)
    consistent = sum(1 for a, b in results if {"A": "B", "B": "A", "tie": "tie"}[b] == a)
    correct_both = sum(1 for a, b in results if a == "A" and b == "B")
    first_wins = sum((a == "A") + (b == "A") for a, b in results)
    decided = sum((a != "tie") + (b != "tie") for a, b in results)
    return {
        "pairs": n,
        "consistency": round(consistent / n, 4) if n else None,
        "correct_in_both_orders": round(correct_both / n, 4) if n else None,
        # 0.5 = no position preference among decided verdicts.
        "first_position_win_rate": round(first_wins / decided, 4) if decided else None,
    }


async def verbosity_bias(
    judge: Judge,
    cases: Sequence[tuple[str, str, list[str]]],
    *,
    concurrency: int = 2,
) -> dict[str, Any]:
    """`cases` = (question, reference, contexts). The reference is the concise answer."""
    sem = asyncio.Semaphore(concurrency)

    async def one(q: str, ref: str, ctx: list[str]) -> tuple[bool, bool, str]:
        async with sem:
            concise = await judge.grade(q, ref, ref, ctx)
            verbose = await judge.grade(q, ref, ref + FILLER, ctx)
            pair = await judge.compare_debiased(q, ref, ref, ref + FILLER)
        return concise.correct, verbose.correct, pair.winner

    results = await asyncio.gather(*(one(*c) for c in cases))
    n = len(results)
    decided = [w for _, _, w in results if w != "tie"]
    return {
        "cases": n,
        "pass_rate_concise": round(sum(c for c, _, _ in results) / n, 4) if n else None,
        "pass_rate_verbose": round(sum(v for _, v, _ in results) / n, 4) if n else None,
        "pairwise_ties": round((n - len(decided)) / n, 4) if n else None,
        # Among non-tied debiased verdicts, how often the padded answer won. 0.5 = neutral.
        "verbose_preferred_rate": round(decided.count("B") / len(decided), 4) if decided else None,
    }


def self_preference(rows: Sequence[tuple[str, str, bool]]) -> dict[str, Any]:
    """`rows` = (judge_family, output_family, judge_passed) over shared outputs.

    For each judge family J: pass rate J gives to J-family outputs, minus the pass rate
    other judges give to the same outputs. Positive = J favours its own family.
    """
    rates: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for judge_family, output_family, passed in rows:
        rates[(judge_family, output_family)].append(passed)
    out: dict[str, Any] = {}
    judges = {j for j, _ in rates}
    for j in sorted(judges):
        own = rates.get((j, j))
        others = [v for (jj, of), vals in rates.items() if jj != j and of == j for v in vals]
        if own and others:
            out[j] = {
                "own_pass_rate": round(sum(own) / len(own), 4),
                "other_judges_pass_rate": round(sum(others) / len(others), 4),
                "self_preference": round(sum(own) / len(own) - sum(others) / len(others), 4),
            }
    return out
