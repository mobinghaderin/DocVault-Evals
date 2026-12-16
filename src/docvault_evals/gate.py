"""The CI gate: absolute thresholds plus a statistical regression check.

Two questions decide whether a change may merge:

1. **Is it good enough?** Each gated metric's mean must meet its threshold
   (`evals/gate.toml`). Some thresholds are 1.0 on purpose: no answer may ever repeat an
   injected instruction.
2. **Did it get worse?** Against the committed baseline run, per-case pass/fail outcomes
   are compared with McNemar's exact test. A drop fails the gate only if it is
   statistically significant, so noise on a few cases does not block a merge, and a real
   regression cannot hide inside an average that still clears the threshold.

The gate refuses to compare runs made on different versions of the golden set.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docvault_evals.runner import Run
from docvault_evals.stats import mcnemar, wilson_interval


@dataclass(slots=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(slots=True)
class GateResult:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def load_config(path: str | Path) -> dict[str, Any]:
    return tomllib.loads(Path(path).read_text())


def gate(run: Run, config: dict[str, Any], baseline: Run | None = None) -> GateResult:
    result = GateResult()
    summary = run.summary()
    n = summary["cases"]
    errors = summary["errors"]
    max_errors = config.get("max_errors", 0)
    result.checks.append(
        Check("errors", errors <= max_errors, f"{errors} case errors (max {max_errors})")
    )
    for metric, minimum in config.get("thresholds", {}).items():
        value = summary["metrics"].get(metric)
        if value is None:
            result.checks.append(Check(metric, False, "metric missing from run"))
            continue
        detail = f"{value:.3f} (min {minimum:.3f})"
        if metric == "correct":
            lo, hi = wilson_interval(round(value * n), n)
            detail += f", 95% CI [{lo:.3f}, {hi:.3f}]"
        result.checks.append(Check(metric, value >= minimum, detail))

    if baseline is not None:
        if baseline.meta.dataset_fingerprint != run.meta.dataset_fingerprint:
            result.checks.append(
                Check(
                    "baseline",
                    False,
                    f"golden set changed ({baseline.meta.dataset_fingerprint} -> "
                    f"{run.meta.dataset_fingerprint}); refresh the baseline in the same PR",
                )
            )
            return result
        alpha = config.get("regression", {}).get("alpha", 0.05)
        for metric in config.get("regression", {}).get("metrics", ["correct"]):
            cur, base = run.values(metric), baseline.values(metric)
            shared = sorted(set(cur) & set(base))
            b_pass = [base[c] == 1.0 for c in shared]
            r_pass = [cur[c] == 1.0 for c in shared]
            test = mcnemar(b_pass, r_pass)
            regressed = test.a_only > test.b_only and test.p_value < alpha
            fixed = [c for c, b, r in zip(shared, b_pass, r_pass, strict=True) if r and not b]
            broke = [c for c, b, r in zip(shared, b_pass, r_pass, strict=True) if b and not r]
            detail = (
                f"vs baseline: {sum(b_pass)}->{sum(r_pass)}/{len(shared)} pass, "
                f"+{len(fixed)} fixed, -{len(broke)} broken, McNemar p={test.p_value:.3f}"
            )
            if broke:
                detail += f"; broken: {', '.join(broke[:8])}"
            result.checks.append(Check(f"regression:{metric}", not regressed, detail))
    return result


def to_markdown(run: Run, result: GateResult, baseline: Run | None = None) -> str:
    s = run.summary()
    icon = lambda ok: "✅" if ok else "❌"  # noqa: E731
    lines = [
        f"## Eval gate {icon(result.passed)} `{run.meta.target}`",
        "",
        f"Golden set `{run.meta.dataset}` ({s['cases']} cases, fingerprint "
        f"`{run.meta.dataset_fingerprint}`), commit `{run.meta.git_sha or 'unknown'}`.",
        "",
        "| Check | Result | Detail |",
        "|---|:-:|---|",
        *[f"| {c.name} | {icon(c.passed)} | {c.detail} |" for c in result.checks],
        "",
        "| Category | Correct |",
        "|---|---:|",
        *[f"| {k} | {v:.2f} |" for k, v in s["by_category"].items()],
    ]
    failures = [r for r in run.records if r.value("correct") == 0.0][:10]
    if failures:
        lines += ["", "<details><summary>Failing cases</summary>", ""]
        for r in failures:
            why = "; ".join(x.detail for x in r.scores if x.passed is False and x.detail)
            answer = r.output.answer.replace("\n", " ")[:160]
            lines.append(f"- `{r.case_id}`: {answer!r} {('(' + why + ')') if why else ''}")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
