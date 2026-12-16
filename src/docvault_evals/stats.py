"""Statistics for comparing eval runs.

An eval score is a sample mean over a few dozen cases, so "62% vs 58%" is often noise.
Every comparison in this repo is paired (both systems answer the same cases) and reports
an interval or a p-value:

* `wilson_interval`: confidence interval for a pass rate. Unlike the normal approximation,
  it behaves at 0%, 100% and small n.
* `bootstrap_ci`: percentile bootstrap for the mean of any per-case metric.
* `paired_bootstrap`: CI and two-sided p-value for the mean difference of two systems on
  the same cases. Resampling cases (not scores) keeps the pairing.
* `mcnemar`: exact test for paired pass/fail outcomes. Only the discordant cases (one
  passes, the other fails) carry information; agreements cancel.
* `sign_flip_test`: paired permutation test for continuous metrics.
* `cases_needed`: how many cases a golden set needs to detect a given improvement.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def wilson_interval(passes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = passes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


@dataclass(slots=True)
class PairedResult:
    mean_a: float
    mean_b: float
    diff: float  # b - a
    ci_low: float
    ci_high: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedResult:
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    d = xb - xa
    n = d.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = d[idx].mean(axis=1)
    # Two-sided p: how often a resample centred on zero is as extreme as the observed mean.
    centred = boot - d.mean()
    p = float((np.abs(centred) >= abs(d.mean())).mean()) if n else 1.0
    return PairedResult(
        mean_a=float(xa.mean()),
        mean_b=float(xb.mean()),
        diff=float(d.mean()),
        ci_low=float(np.quantile(boot, alpha / 2)),
        ci_high=float(np.quantile(boot, 1 - alpha / 2)),
        p_value=max(p, 1 / n_resamples),
        n=n,
    )


@dataclass(slots=True)
class McNemarResult:
    a_only: int  # cases A passes and B fails
    b_only: int  # cases B passes and A fails
    p_value: float

    @property
    def discordant(self) -> int:
        return self.a_only + self.b_only


def mcnemar(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> McNemarResult:
    """Exact (binomial) McNemar test, two-sided."""
    if len(a_pass) != len(b_pass):
        raise ValueError("paired samples must have the same length")
    a_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        return McNemarResult(0, 0, 1.0)
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemarResult(a_only, b_only, min(1.0, 2 * tail))


def sign_flip_test(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 10_000, seed: int = 0
) -> float:
    """Paired permutation test: under H0 the sign of each difference is a coin flip."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if d.size == 0 or not d.any():
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, d.size))
    null = np.abs((signs * d).mean(axis=1))
    return float(max((null >= abs(d.mean())).mean(), 1 / n_resamples))


def cases_needed(
    p_base: float, delta: float, *, discordance: float | None = None, power: float = 0.8
) -> int:
    """Approximate paired cases needed to detect `delta` with McNemar at alpha=0.05.

    `discordance` is the expected share of cases where the two systems disagree; by
    default it is estimated as if outcomes were independent (a conservative upper bound).
    """
    z_a, z_b = 1.959964, {0.8: 0.841621, 0.9: 1.281552}.get(power, 0.841621)
    p_new = min(1.0, p_base + delta)
    pd = discordance or (p_base * (1 - p_new) + p_new * (1 - p_base))
    if delta <= 0 or pd <= 0:
        raise ValueError("delta and discordance must be positive")
    n = (z_a * math.sqrt(pd) + z_b * math.sqrt(pd - delta**2)) ** 2 / delta**2
    return math.ceil(n)


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> float:
    """Agreement between two raters beyond chance. 1 = perfect, 0 = chance level."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label sequences")
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((list(a).count(lbl) / n) * (list(b).count(lbl) / n) for lbl in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Sequence[Sequence[object]]) -> float:
    """Agreement among a fixed number of raters per item (rows = items)."""
    labels = sorted({r for row in ratings for r in row}, key=str)
    m = len(ratings[0])
    if any(len(row) != m for row in ratings) or m < 2:
        raise ValueError("every item needs the same number (>=2) of ratings")
    counts = np.array([[list(row).count(lbl) for lbl in labels] for row in ratings], float)
    n_items = counts.shape[0]
    p_j = counts.sum(axis=0) / (n_items * m)
    p_i = ((counts**2).sum(axis=1) - m) / (m * (m - 1))
    pbar, pe = p_i.mean(), (p_j**2).sum()
    return 1.0 if pe == 1 else float((pbar - pe) / (1 - pe))
