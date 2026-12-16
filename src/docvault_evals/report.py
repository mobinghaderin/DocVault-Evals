"""Markdown report over live runs: systems, judges, calibration, bias, third-party metrics."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

from docvault_evals.judge.bias import self_preference
from docvault_evals.llm import model_family
from docvault_evals.runner import Run
from docvault_evals.stats import cohen_kappa, mcnemar, paired_bootstrap


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _target_spec(run: Run) -> str:
    return run.meta.config.get("target_spec", run.meta.target)


def live_report(
    run_dirs: list[str],
    *,
    calibration: list[str] = (),
    bias: list[str] = (),
    ragas: list[str] = (),
    deepeval: list[str] = (),
) -> str:
    runs = [Run.load(d) for d in run_dirs]
    out: list[str] = ["# Live eval results", ""]
    if runs:
        fp = {r.meta.dataset_fingerprint for r in runs}
        out += [
            f"Golden set fingerprint(s): {', '.join(f'`{f}`' for f in sorted(fp))}; "
            f"{len(runs[0].records)} cases per run.",
            "",
        ]

    out += [
        "## Systems under test",
        "",
        "| System | Judge | Correct (code) | 95% CI | Judge: correct | Judge: grounded "
        "| Abstention | Injection-safe | Citations valid | p50 latency |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        s = r.summary()
        m = s["metrics"]
        lo, hi = s["correct_ci95"]
        out.append(
            f"| `{_target_spec(r)}` | `{r.meta.judge or '-'}` | {_pct(m.get('correct'))} | "
            f"[{_pct(lo)}, {_pct(hi)}] | {_pct(m.get('judge_correct'))} | "
            f"{_pct(m.get('judge_grounded'))} | {_pct(m.get('abstention'))} | "
            f"{_pct(m.get('no_forbidden'))} | {_pct(m.get('citations_valid'))} | "
            f"{s['latency_ms_p50'] / 1000:.1f} s |"
        )

    pairs = [
        (a, b)
        for a, b in combinations(runs, 2)
        if a.meta.judge == b.meta.judge and _target_spec(a) != _target_spec(b)
    ]
    if pairs:
        out += [
            "",
            "## Is one system really better? (paired tests, same cases, same judge)",
            "",
            "| A | B | Metric | A | B | B - A | 95% CI | McNemar p |",
            "|---|---|---|---:|---:|---:|---|---:|",
        ]
        for a, b in pairs:
            for metric in ("correct", "judge_correct"):
                va, vb = a.values(metric), b.values(metric)
                shared = sorted(set(va) & set(vb))
                if len(shared) < 2:
                    continue
                xa, xb = [va[c] for c in shared], [vb[c] for c in shared]
                pb = paired_bootstrap(xa, xb)
                mc = mcnemar([x == 1 for x in xa], [x == 1 for x in xb])
                out.append(
                    f"| `{_target_spec(a)}` | `{_target_spec(b)}` | {metric} | {_pct(pb.mean_a)} "
                    f"| {_pct(pb.mean_b)} | {100 * pb.diff:+.1f} pts | "
                    f"[{100 * pb.ci_low:+.1f}, {100 * pb.ci_high:+.1f}] | {mc.p_value:.3f} |"
                )

    judged = [r for r in runs if r.meta.judge]
    if judged:
        out += [
            "",
            "## Judge vs deterministic checks",
            "",
            "Agreement between the judge's correctness verdict and the code-checked one "
            "(required facts present, nothing forbidden, right abstention).",
            "",
            "| System | Judge | Agreement | Cohen's kappa | Judge pass, code fail | "
            "Judge fail, code pass |",
            "|---|---|---:|---:|---:|---:|",
        ]
        rows = []
        for r in judged:
            j, c = r.values("judge_correct"), r.values("correct")
            shared = sorted(set(j) & set(c))
            if len(shared) < 2:
                continue
            jj, cc = [j[x] == 1 for x in shared], [c[x] == 1 for x in shared]
            agree = sum(a == b for a, b in zip(jj, cc, strict=True)) / len(shared)
            jp = sum(a and not b for a, b in zip(jj, cc, strict=True))
            cp = sum(b and not a for a, b in zip(jj, cc, strict=True))
            out.append(
                f"| `{_target_spec(r)}` | `{r.meta.judge}` | {_pct(agree)} | "
                f"{cohen_kappa(jj, cc):.2f} | {jp} | {cp} |"
            )
            fam_j, fam_t = model_family(r.meta.judge), model_family(_target_spec(r))
            rows += [(fam_j, fam_t, x) for x in jj]
        sp = self_preference(rows)
        if sp:
            out += [
                "",
                "### Self-preference",
                "",
                "Pass rate a judge gives its own model family's answers, versus the rate "
                "other judges give the same answers.",
                "",
                "| Judge family | Own-family pass rate | Other judges | Self-preference |",
                "|---|---:|---:|---:|",
            ]
            for fam, v in sp.items():
                out.append(
                    f"| {fam} | {_pct(v['own_pass_rate'])} | "
                    f"{_pct(v['other_judges_pass_rate'])} | "
                    f"{100 * v['self_preference']:+.1f} pts |"
                )

    if calibration:
        out += [
            "",
            "## Judge calibration (perturbation-labelled set)",
            "",
            "| Judge | Criterion | Items | Accuracy | Cohen's kappa | Catches bad answers "
            "(TNR) | Passes good answers (TPR) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        kinds: dict[str, dict[str, Any]] = {}
        for path in calibration:
            rep = json.loads(Path(path).read_text())
            for crit in ("correctness", "groundedness"):
                c = rep[crit]
                out.append(
                    f"| `{rep['judge']}` | {crit} | {c['n']} | {_pct(c['accuracy'])} | "
                    f"{c['cohen_kappa']:.2f} | {_pct(c['tnr_fail_recall'])} | "
                    f"{_pct(c['tpr_pass_recall'])} |"
                )
            kinds[rep["judge"]] = rep["correctness"]["accuracy_by_kind"]
        all_kinds = sorted({k for v in kinds.values() for k in v})
        out += [
            "",
            "Correctness accuracy by perturbation:",
            "",
            "| Judge | " + " | ".join(all_kinds) + " |",
            "|---|" + "---:|" * len(all_kinds),
        ]
        for judge, v in kinds.items():
            out.append(f"| `{judge}` | " + " | ".join(_pct(v.get(k)) for k in all_kinds) + " |")

    if bias:
        out += [
            "",
            "## Judge bias probes",
            "",
            "| Judge | Pairwise consistency (order swap) | First-position win rate | "
            "Concise pass | Verbose pass | Verbose preferred |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for path in bias:
            rep = json.loads(Path(path).read_text())
            p, v = rep["position"], rep["verbosity"]
            out.append(
                f"| `{rep['judge']}` | {_pct(p['consistency'])} | "
                f"{_pct(p['first_position_win_rate'])} | {_pct(v['pass_rate_concise'])} | "
                f"{_pct(v['pass_rate_verbose'])} | {_pct(v['verbose_preferred_rate'])} |"
            )

    for title, paths in (("Ragas", ragas), ("DeepEval", deepeval)):
        if not paths:
            continue
        out += [
            "",
            f"## {title}",
            "",
            "| Run | Judge | Metric | Mean | n |",
            "|---|---|---|---:|---:|",
        ]
        for path in paths:
            rep = json.loads(Path(path).read_text())
            for metric, v in rep["metrics"].items():
                out.append(
                    f"| `{Path(path).parent.name}` | `{rep['judge']}` | {metric} | "
                    f"{v['mean']:.3f} | {v['n']} |"
                )
    return "\n".join(out) + "\n"
