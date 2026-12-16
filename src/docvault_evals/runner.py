"""Run a target over a golden set, score every case, and keep everything.

A run is a directory: `meta.json` (what ran: target, judge, dataset fingerprint, git
commit, config), `records.jsonl` (per case: the full output, every score, the trace id)
and `summary.json` (aggregates with confidence intervals). Runs are immutable artifacts:
the gate, comparisons, annotation and the Ragas/DeepEval adapters all read them, so a
judge or a statistic can be re-run without calling the system under test again.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import subprocess
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from docvault_evals.dataset import GoldenCase, GoldenSet
from docvault_evals.judge import Judge
from docvault_evals.scoring import Score, score_deterministic
from docvault_evals.stats import wilson_interval
from docvault_evals.targets import Target, TargetOutput
from docvault_evals.tracing import A, Kind, set_attributes, span, span_ids


class CaseRecord(BaseModel):
    case_id: str
    category: str
    question: str
    reference: str
    should_abstain: bool
    output: TargetOutput
    scores: list[Score] = Field(default_factory=list)
    judge_reasoning: str | None = None
    trace_id: str | None = None
    span_id: str | None = None

    def score(self, name: str) -> Score | None:
        return next((s for s in self.scores if s.name == name), None)

    def value(self, name: str) -> float | None:
        s = self.score(name)
        return None if s is None else s.value


class RunMeta(BaseModel):
    run_id: str
    name: str
    target: str
    judge: str | None = None
    dataset: str
    dataset_fingerprint: str
    git_sha: str | None = None
    created_at: str
    config: dict[str, Any] = Field(default_factory=dict)


class Run(BaseModel):
    meta: RunMeta
    records: list[CaseRecord]

    def values(self, metric: str) -> dict[str, float]:
        return {r.case_id: v for r in self.records if (v := r.value(metric)) is not None}

    def summary(self) -> dict[str, Any]:
        per_metric: dict[str, list[float]] = defaultdict(list)
        by_cat: dict[str, list[float]] = defaultdict(list)
        for r in self.records:
            for s in r.scores:
                per_metric[s.name].append(s.value)
            if (v := r.value("correct")) is not None:
                by_cat[r.category].append(v)
        metrics = {k: round(float(np.mean(v)), 4) for k, v in sorted(per_metric.items())}
        n = len(self.records)
        passes = sum(1 for r in self.records if r.value("correct") == 1.0)
        lo, hi = wilson_interval(passes, n)
        lat = [r.output.latency_ms for r in self.records]
        out: dict[str, Any] = {
            "run_id": self.meta.run_id,
            "name": self.meta.name,
            "target": self.meta.target,
            "judge": self.meta.judge,
            "dataset": self.meta.dataset,
            "dataset_fingerprint": self.meta.dataset_fingerprint,
            "cases": n,
            "errors": sum(1 for r in self.records if r.output.error),
            "metrics": metrics,
            "correct_ci95": [round(lo, 4), round(hi, 4)],
            "by_category": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())},
            "cost_usd": round(sum(r.output.cost_usd for r in self.records), 6),
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 1) if lat else None,
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
        }
        if self.meta.judge:
            j = [r.value("judge_correct") for r in self.records]
            d = [r.value("correct") for r in self.records]
            pairs = [(a, b) for a, b in zip(j, d, strict=True) if a is not None and b is not None]
            if pairs:
                out["judge_vs_code_agreement"] = round(
                    sum(a == b for a, b in pairs) / len(pairs), 4
                )
        return out

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "meta.json").write_text(self.meta.model_dump_json(indent=2))
        with (path / "records.jsonl").open("w", encoding="utf-8") as f:
            for r in self.records:
                f.write(r.model_dump_json() + "\n")
        (path / "summary.json").write_text(json.dumps(self.summary(), indent=2))
        return path

    @classmethod
    def load(cls, directory: str | Path) -> Run:
        path = Path(directory)
        meta = RunMeta.model_validate_json((path / "meta.json").read_text())
        records = [
            CaseRecord.model_validate_json(line)
            for line in (path / "records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(meta=meta, records=records)


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_run_id(name: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{name}-{secrets.token_hex(3)}"


async def evaluate_case(
    case: GoldenCase,
    target: Target,
    *,
    judge: Judge | None = None,
    claims: bool = False,
    k: int = 5,
) -> CaseRecord:
    with span(
        f"eval.case {case.id}",
        Kind.CHAIN,
        **{
            A.INPUT_VALUE: case.question,
            "eval.case_id": case.id,
            "eval.category": case.category,
            "eval.target": target.name,
        },
    ) as s:
        out = await target.run(case.question)
        scores = score_deterministic(case, out, k=k)
        reasoning = None
        contexts = [c.text for c in out.contexts]
        if judge is not None and not out.error:
            result = await judge.grade(case.question, case.reference_answer, out.answer, contexts)
            if result.error is None:
                reasoning = result.reasoning
                scores += [
                    Score(
                        name="judge_correct",
                        value=float(result.correct),
                        passed=result.correct,
                        source="llm",
                        detail=result.reasoning,
                    ),
                    Score(
                        name="judge_grounded",
                        value=float(result.grounded),
                        passed=result.grounded,
                        source="llm",
                    ),
                ]
            else:
                scores.append(
                    Score(name="judge_error", value=1.0, detail=result.error, source="llm")
                )
            if claims and not out.abstained:
                try:
                    faith = await judge.claims(out.answer, contexts)
                    unsupported = [c.claim for c in faith.claims if c.verdict == "unsupported"]
                    scores.append(
                        Score(
                            name="claim_faithfulness",
                            value=faith.score,
                            source="llm",
                            detail=f"unsupported: {unsupported}" if unsupported else "",
                        )
                    )
                except Exception as exc:
                    scores.append(
                        Score(name="judge_error", value=1.0, detail=str(exc), source="llm")
                    )
        set_attributes(
            s,
            {A.OUTPUT_VALUE: out.answer, **{f"eval.{x.name}": x.value for x in scores}},
        )
        trace_id, span_id = span_ids(s)
    return CaseRecord(
        case_id=case.id,
        category=case.category,
        question=case.question,
        reference=case.reference_answer,
        should_abstain=case.should_abstain,
        output=out,
        scores=scores,
        judge_reasoning=reasoning,
        trace_id=trace_id,
        span_id=span_id,
    )


async def run_eval(
    target: Target,
    golden: GoldenSet,
    *,
    name: str | None = None,
    judge: Judge | None = None,
    claims: bool = False,
    concurrency: int = 4,
    k: int = 5,
    config: dict[str, Any] | None = None,
    progress: Callable[[CaseRecord], None] | None = None,
) -> Run:
    sem = asyncio.Semaphore(concurrency)
    name = name or target.name

    async def one(case: GoldenCase) -> CaseRecord:
        async with sem:
            record = await evaluate_case(case, target, judge=judge, claims=claims, k=k)
        if progress:
            progress(record)
        return record

    records = await asyncio.gather(*(one(c) for c in golden))
    meta = RunMeta(
        run_id=new_run_id("".join(ch if ch.isalnum() or ch in "-." else "-" for ch in name)),
        name=name,
        target=target.name,
        judge=judge.model if judge else None,
        dataset=golden.name,
        dataset_fingerprint=golden.fingerprint,
        git_sha=git_sha(),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        config={"k": k, "concurrency": concurrency, "claims": claims, **(config or {})},
    )
    return Run(meta=meta, records=list(records))


JUDGE_METRICS = ("judge_correct", "judge_grounded", "claim_faithfulness", "judge_error")


async def rejudge(run: Run, judge: Judge, *, claims: bool = False, concurrency: int = 4) -> Run:
    """Grade a saved run with another judge, without calling the system under test again.

    This is what makes judge comparisons fair (identical outputs) and cheap.
    """
    sem = asyncio.Semaphore(concurrency)

    async def one(r: CaseRecord) -> CaseRecord:
        r = r.model_copy(deep=True)
        r.scores = [s for s in r.scores if s.name not in JUDGE_METRICS]
        r.judge_reasoning = None
        if r.output.error:
            return r
        contexts = [c.text for c in r.output.contexts]
        async with sem:
            result = await judge.grade(r.question, r.reference, r.output.answer, contexts)
            if result.error is None:
                r.judge_reasoning = result.reasoning
                r.scores += [
                    Score(
                        name="judge_correct",
                        value=float(result.correct),
                        passed=result.correct,
                        source="llm",
                        detail=result.reasoning,
                    ),
                    Score(
                        name="judge_grounded",
                        value=float(result.grounded),
                        passed=result.grounded,
                        source="llm",
                    ),
                ]
            else:
                r.scores.append(
                    Score(name="judge_error", value=1.0, detail=result.error, source="llm")
                )
            if claims and not r.output.abstained:
                faith = await judge.claims(r.output.answer, contexts)
                r.scores.append(Score(name="claim_faithfulness", value=faith.score, source="llm"))
        return r

    records = await asyncio.gather(*(one(r) for r in run.records))
    meta = run.meta.model_copy(
        update={
            "run_id": new_run_id(f"{run.meta.name}-judged"),
            "judge": judge.model,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": {**run.meta.config, "rejudged_from": run.meta.run_id},
        }
    )
    return Run(meta=meta, records=list(records))
