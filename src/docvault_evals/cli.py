"""Command-line interface: `docvault-evals <command>`.

lint                         validate the golden set against the corpus
run                          run a target over the golden set (optionally judged)
gate                         CI gate: thresholds + significance vs a baseline
compare                      paired significance tests between two runs
calibration-set              (re)build the perturbation-labelled judge calibration set
calibrate                    judge vs labels: confusion matrix, kappa, per-kind accuracy
bias                         position and verbosity bias probes for a judge
annotate queue|serve|report  human annotation workflow
ragas / deepeval             third-party metrics over a saved run
phoenix                      attach a run's scores to its traces in Phoenix
runs                         list tracked runs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from docvault_evals.config import Settings
from docvault_evals.corpus import load_corpus
from docvault_evals.dataset import lint, load_golden
from docvault_evals.retrieval import MemoryRetriever


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _target(spec: str, settings: Settings, retriever: MemoryRetriever, args):
    from docvault_evals.targets import HttpRagTarget, extractive_target, llm_target

    if spec == "extractive":
        return extractive_target(retriever, k=args.k, mode=args.mode)
    if spec == "http":
        key = settings.docvault_rag_api_key
        if key is None:
            sys.exit("DOCVAULT_RAG_API_KEY is required for the http target")
        return HttpRagTarget(
            settings.docvault_rag_url, key.get_secret_value(), retriever.corpus, k=args.k
        )
    from docvault_evals.llm import build_gateway

    return llm_target(retriever, build_gateway(settings), spec, k=args.k, mode=args.mode)


async def cmd_lint(args, settings: Settings) -> int:
    corpus = await load_corpus(settings.corpus_dir)
    golden = load_golden(args.golden or settings.golden_path)
    problems = lint(golden, corpus.doc_ids)
    _print(
        {
            "cases": len(golden),
            "by_category": golden.stats(),
            "fingerprint": golden.fingerprint,
            "chunks": len(corpus.chunks),
            "problems": problems,
        }
    )
    return 1 if problems else 0


async def cmd_run(args, settings: Settings) -> int:
    from docvault_evals import tracing
    from docvault_evals.runner import run_eval
    from docvault_evals.tracking import Tracker

    endpoint = args.otlp or settings.otel_exporter_otlp_traces_endpoint
    tracing.setup_tracing(
        service_name=settings.otel_service_name,
        project=settings.phoenix_project,
        otlp_endpoint=endpoint,
        headers={"authorization": f"Bearer {settings.phoenix_api_key.get_secret_value()}"}
        if settings.phoenix_api_key
        else None,
    )
    corpus = await load_corpus(settings.corpus_dir)
    golden = load_golden(args.golden or settings.golden_path)
    if args.category:
        golden = golden.filter(categories=args.category)
    if args.limit:
        golden = golden.sample(args.limit, seed=args.seed)
    retriever = MemoryRetriever(corpus)
    target = _target(args.target, settings, retriever, args)
    judge = None
    if args.judge:
        from docvault_evals.judge import Judge
        from docvault_evals.llm import build_gateway

        judge = Judge(build_gateway(settings), args.judge)

    done = 0

    def progress(record) -> None:
        nonlocal done
        done += 1
        mark = "pass" if record.value("correct") == 1.0 else "FAIL"
        print(f"[{done}/{len(golden)}] {mark} {record.case_id}", file=sys.stderr, flush=True)

    run = await run_eval(
        target,
        golden,
        name=args.name,
        judge=judge,
        claims=args.claims,
        concurrency=args.concurrency,
        k=args.k,
        config={"mode": args.mode, "target_spec": args.target},
        progress=progress,
    )
    out_dir = Path(args.out) if args.out else settings.runs_dir / run.meta.run_id
    run.save(out_dir)
    tracker = Tracker(settings.runs_dir / "tracking.sqlite")
    tracker.log(run, path=out_dir)
    tracker.close()
    if args.mlflow:
        from docvault_evals.tracking import log_mlflow

        log_mlflow(run, out_dir)
    tracing.shutdown()
    summary = run.summary()
    if judge is not None:
        summary["judge_cost_usd"] = round(judge.cost_usd, 6)
        summary["judge_calls"] = judge.calls
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _print(summary | {"run_dir": str(out_dir)})
    return 0


async def cmd_rejudge(args, settings: Settings) -> int:
    from docvault_evals.judge import Judge
    from docvault_evals.llm import build_gateway
    from docvault_evals.runner import Run, rejudge

    judge = Judge(build_gateway(settings), args.judge)
    run = await rejudge(Run.load(args.run), judge, claims=args.claims, concurrency=args.concurrency)
    run.save(args.out)
    summary = run.summary() | {
        "judge_cost_usd": round(judge.cost_usd, 6),
        "judge_calls": judge.calls,
    }
    Path(args.out, "summary.json").write_text(json.dumps(summary, indent=2))
    _print(summary)
    return 0


async def cmd_report(args, settings: Settings) -> int:
    from docvault_evals.report import live_report

    md = live_report(
        args.runs,
        calibration=args.calibration,
        bias=args.bias,
        ragas=args.ragas,
        deepeval=args.deepeval,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md)
    print(md)
    return 0


async def cmd_gate(args, settings: Settings) -> int:
    from docvault_evals.gate import gate, load_config, to_markdown
    from docvault_evals.runner import Run

    run = Run.load(args.run)
    baseline = Run.load(args.baseline) if args.baseline else None
    result = gate(run, load_config(args.config), baseline)
    md = to_markdown(run, result, baseline)
    print(md)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(md)
    if args.report:
        Path(args.report).write_text(md)
    return 0 if result.passed else 1


async def cmd_compare(args, settings: Settings) -> int:
    from docvault_evals.runner import Run
    from docvault_evals.stats import mcnemar, paired_bootstrap

    a, b = Run.load(args.a), Run.load(args.b)
    if a.meta.dataset_fingerprint != b.meta.dataset_fingerprint:
        sys.exit("runs were made on different golden sets; refusing to compare")
    out: dict[str, Any] = {"a": a.meta.name, "b": b.meta.name, "metrics": {}}
    for metric in args.metric:
        va, vb = a.values(metric), b.values(metric)
        shared = sorted(set(va) & set(vb))
        if len(shared) < 2:
            continue
        xa, xb = [va[c] for c in shared], [vb[c] for c in shared]
        pb = paired_bootstrap(xa, xb)
        entry = {
            "n": pb.n,
            "a": round(pb.mean_a, 4),
            "b": round(pb.mean_b, 4),
            "diff_b_minus_a": round(pb.diff, 4),
            "ci95": [round(pb.ci_low, 4), round(pb.ci_high, 4)],
            "bootstrap_p": round(pb.p_value, 4),
        }
        if set(xa) | set(xb) <= {0.0, 1.0}:
            m = mcnemar([x == 1.0 for x in xa], [x == 1.0 for x in xb])
            entry["mcnemar"] = {"a_only": m.a_only, "b_only": m.b_only, "p": round(m.p_value, 4)}
        out["metrics"][metric] = entry
    _print(out)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
    return 0


async def _contexts_for(golden, corpus) -> dict[str, list[str]]:
    retriever = MemoryRetriever(corpus)
    out: dict[str, list[str]] = {}
    for case in golden:
        if case.relevant_docs:
            out[case.id] = [
                f"{c.context}\n{c.content}"
                for c in corpus.chunks
                if c.source_ref in case.relevant_docs
            ]
        else:
            hits = (await retriever.search(case.question, k=3)).hits
            out[case.id] = [f"{h.chunk.context}\n{h.chunk.content}" for h in hits]
    return out


async def cmd_calibration_set(args, settings: Settings) -> int:
    from docvault_evals.judge.calibration import build_calibration_set

    corpus = await load_corpus(settings.corpus_dir)
    golden = load_golden(args.golden or settings.golden_path)
    items = build_calibration_set(golden, await _contexts_for(golden, corpus))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(i.model_dump_json() + "\n" for i in items))
    _print({"items": len(items), "out": args.out})
    return 0


def _load_items(path: str):
    from docvault_evals.judge.calibration import CalibrationItem

    return [
        CalibrationItem.model_validate_json(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


async def cmd_calibrate(args, settings: Settings) -> int:
    from docvault_evals.judge import Judge
    from docvault_evals.judge.calibration import calibration_report
    from docvault_evals.llm import build_gateway

    items = _load_items(args.items)
    if args.limit:
        items = items[: args.limit]
    judge = Judge(build_gateway(settings), args.judge)
    sem = asyncio.Semaphore(args.concurrency)
    verdicts: dict[str, tuple[bool, bool]] = {}
    errors = 0

    async def one(it) -> None:
        nonlocal errors
        async with sem:
            r = await judge.grade(it.question, it.reference, it.answer, it.contexts)
        if r.error:
            errors += 1
        else:
            verdicts[it.id] = (r.correct, r.grounded)
        print(f"[{len(verdicts) + errors}/{len(items)}] {it.id}", file=sys.stderr, flush=True)

    await asyncio.gather(*(one(it) for it in items))
    report = {
        "judge": args.judge,
        "items": len(items),
        "errors": errors,
        "cost_usd": round(judge.cost_usd, 6),
        **calibration_report(items, verdicts),
    }
    _print(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


async def cmd_bias(args, settings: Settings) -> int:
    from docvault_evals.judge import Judge
    from docvault_evals.judge.bias import PairProbe, position_bias, verbosity_bias
    from docvault_evals.llm import build_gateway

    items = _load_items(args.items)
    by_case: dict[str, dict[str, Any]] = {}
    for it in items:
        by_case.setdefault(it.case_id, {})[it.kind] = it
    probes, verbose_cases = [], []
    for kinds in by_case.values():
        ref = kinds.get("reference")
        if ref is None:
            continue
        for bad in ("wrong_number", "fabricated"):
            if bad in kinds:
                probes.append(PairProbe(ref.question, ref.reference, ref.answer, kinds[bad].answer))
        verbose_cases.append((ref.question, ref.reference, ref.contexts))
    if args.limit:
        probes, verbose_cases = probes[: args.limit], verbose_cases[: args.limit]
    judge = Judge(build_gateway(settings), args.judge)
    report = {
        "judge": args.judge,
        "position": await position_bias(judge, probes, concurrency=args.concurrency),
        "verbosity": await verbosity_bias(judge, verbose_cases, concurrency=args.concurrency),
    }
    report["cost_usd"] = round(judge.cost_usd, 6)
    _print(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


async def cmd_annotate(args, settings: Settings) -> int:
    from docvault_evals.annotation import AnnotationStore, build_queue
    from docvault_evals.annotation.agreement import consensus, inter_annotator, judge_vs_human
    from docvault_evals.annotation.store import save_queue
    from docvault_evals.runner import Run

    if args.action == "queue":
        run = Run.load(args.run)
        items = build_queue(run, size=args.size)
        path = Path(args.queue or Path(args.run) / "queue.jsonl")
        save_queue(items, path)
        _print({"items": len(items), "queue": str(path)})
        return 0
    if args.action == "serve":
        import uvicorn

        from docvault_evals.annotation.app import create_app

        uvicorn.run(
            create_app(args.queue, args.store, args.annotator), host="127.0.0.1", port=args.port
        )
        return 0
    store = AnnotationStore(args.store)
    report: dict[str, Any] = {}
    for criterion in ("correctness", "groundedness"):
        labels = store.labels(criterion)
        entry: dict[str, Any] = {"inter_annotator": inter_annotator(labels)}
        if args.run:
            run = Run.load(args.run)
            metric = "judge_correct" if criterion == "correctness" else "judge_grounded"
            judge = {
                f"{run.meta.run_id}:{r.case_id}": r.value(metric) == 1.0
                for r in run.records
                if r.value(metric) is not None
            }
            entry["judge_vs_human"] = judge_vs_human(consensus(labels), judge)
        report[criterion] = entry
    _print(report)
    return 0


async def cmd_ragas(args, settings: Settings) -> int:
    from docvault_evals.integrations.ragas_eval import GatewayRagasLLM, score_run, summarize
    from docvault_evals.llm import build_gateway
    from docvault_evals.runner import Run

    run = Run.load(args.run)
    results = await score_run(
        run,
        GatewayRagasLLM(build_gateway(settings), args.judge),
        limit=args.limit,
        concurrency=args.concurrency,
    )
    report = {"judge": args.judge, "cases": len(results), "metrics": summarize(results)}
    _print(report)
    Path(args.run, "ragas.json").write_text(
        json.dumps(
            report | {"per_case": {k: [s.model_dump() for s in v] for k, v in results.items()}},
            indent=2,
        )
    )
    return 0


async def cmd_deepeval(args, settings: Settings) -> int:
    from docvault_evals.integrations.deepeval_eval import GatewayDeepEvalLLM, score_run
    from docvault_evals.integrations.ragas_eval import summarize
    from docvault_evals.llm import build_gateway
    from docvault_evals.runner import Run

    run = Run.load(args.run)
    results = await score_run(
        run,
        GatewayDeepEvalLLM(build_gateway(settings), args.judge),
        limit=args.limit,
        concurrency=args.concurrency,
    )
    report = {"judge": args.judge, "cases": len(results), "metrics": summarize(results)}
    _print(report)
    Path(args.run, "deepeval.json").write_text(
        json.dumps(
            report | {"per_case": {k: [s.model_dump() for s in v] for k, v in results.items()}},
            indent=2,
        )
    )
    return 0


async def cmd_phoenix(args, settings: Settings) -> int:
    from docvault_evals.integrations.phoenix import annotate_run, fetch_spans
    from docvault_evals.runner import Run

    run = Run.load(args.run)
    key = settings.phoenix_api_key.get_secret_value() if settings.phoenix_api_key else None
    n = annotate_run(run, base_url=settings.phoenix_url, api_key=key)
    spans = fetch_spans(
        base_url=settings.phoenix_url, project=settings.phoenix_project, api_key=key
    )
    kinds: dict[str, int] = {}
    for s in spans:
        kind = s.get("span_kind") or s.get("attributes", {}).get("openinference.span.kind", "?")
        kinds[kind] = kinds.get(kind, 0) + 1
    _print({"annotations": n, "spans_in_phoenix": len(spans), "by_kind": kinds})
    return 0 if n and spans else 1


async def cmd_runs(args, settings: Settings) -> int:
    from docvault_evals.tracking import Tracker

    tracker = Tracker(settings.runs_dir / "tracking.sqlite")
    for r in tracker.runs(args.limit):
        m = r["metrics"]
        print(
            f"{r['created_at']}  {r['run_id']:<48} correct={m.get('correct', float('nan')):.3f}"
            f"  judge={r['judge'] or '-'}  data={r['fingerprint']}  git={r['git_sha'] or '-'}"
        )
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docvault-evals",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("lint")
    s.add_argument("--golden")
    s.set_defaults(fn=cmd_lint)

    s = sub.add_parser("run")
    s.add_argument(
        "--target",
        default="extractive",
        help="extractive | http | provider:model (e.g. ollama:qwen2.5:3b)",
    )
    s.add_argument("--judge", help="provider:model of the LLM judge")
    s.add_argument("--claims", action="store_true", help="also run claim-level faithfulness")
    s.add_argument("--golden")
    s.add_argument("--category", action="append")
    s.add_argument("--limit", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid"])
    s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--name")
    s.add_argument("--out")
    s.add_argument("--otlp", help="OTLP/HTTP traces endpoint, e.g. http://localhost:6006/v1/traces")
    s.add_argument("--mlflow", action="store_true")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("rejudge", help="grade a saved run with another judge")
    s.add_argument("--run", required=True)
    s.add_argument("--judge", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--claims", action="store_true")
    s.add_argument("--concurrency", type=int, default=2)
    s.set_defaults(fn=cmd_rejudge)

    s = sub.add_parser("report", help="markdown report over live runs")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--calibration", nargs="*", default=[])
    s.add_argument("--bias", nargs="*", default=[])
    s.add_argument("--ragas", nargs="*", default=[])
    s.add_argument("--deepeval", nargs="*", default=[])
    s.add_argument("--out", default="results/live.md")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("gate")
    s.add_argument("--run", required=True)
    s.add_argument("--baseline")
    s.add_argument("--config", default="evals/gate.toml")
    s.add_argument("--report")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument(
        "--metric",
        action="append",
        default=None,
        help="repeatable; default: correct, judge_correct, fact_recall",
    )
    s.add_argument("--out")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("calibration-set")
    s.add_argument("--golden")
    s.add_argument("--out", default="data/calibration/v1.jsonl")
    s.set_defaults(fn=cmd_calibration_set)

    for name, fn in (("calibrate", cmd_calibrate), ("bias", cmd_bias)):
        s = sub.add_parser(name)
        s.add_argument("--judge", required=True)
        s.add_argument("--items", default="data/calibration/v1.jsonl")
        s.add_argument("--limit", type=int)
        s.add_argument("--concurrency", type=int, default=2)
        s.add_argument("--out")
        s.set_defaults(fn=fn)

    s = sub.add_parser("annotate")
    s.add_argument("action", choices=["queue", "serve", "report"])
    s.add_argument("--run")
    s.add_argument("--queue")
    s.add_argument("--size", type=int, default=30)
    s.add_argument("--store", default="data/annotations/labels.jsonl")
    s.add_argument("--annotator", default=os.environ.get("USER", "annotator"))
    s.add_argument("--port", type=int, default=8400)
    s.set_defaults(fn=cmd_annotate)

    for name, fn in (("ragas", cmd_ragas), ("deepeval", cmd_deepeval)):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--judge", required=True)
        s.add_argument("--limit", type=int)
        s.add_argument("--concurrency", type=int, default=2)
        s.set_defaults(fn=fn)

    s = sub.add_parser("phoenix")
    s.add_argument("--run", required=True)
    s.set_defaults(fn=cmd_phoenix)

    s = sub.add_parser("runs")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_runs)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "compare" and not args.metric:
        args.metric = ["correct", "judge_correct", "fact_recall"]
    sys.exit(asyncio.run(args.fn(args, Settings())))


if __name__ == "__main__":
    main()
