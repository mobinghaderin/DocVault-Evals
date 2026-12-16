from docvault_evals.gate import gate, to_markdown
from docvault_evals.judge import Judge
from docvault_evals.runner import Run, run_eval
from docvault_evals.targets import extractive_target
from tests.conftest import grade_json, scripted_gateway

CONFIG = {
    "max_errors": 0,
    "thresholds": {"correct": 0.5, "no_forbidden": 1.0, "retrieval_hit@5": 0.9},
    "regression": {"metrics": ["correct"], "alpha": 0.05},
}


async def test_run_is_deterministic_and_round_trips(golden, retriever, tmp_path):
    a = await run_eval(extractive_target(retriever), golden)
    b = await run_eval(extractive_target(retriever), golden)
    assert a.values("correct") == b.values("correct")
    assert a.meta.dataset_fingerprint == golden.fingerprint
    a.save(tmp_path / "run")
    loaded = Run.load(tmp_path / "run")
    assert loaded.summary() == a.summary()
    s = a.summary()
    assert s["cases"] == len(golden) and s["errors"] == 0
    assert s["correct_ci95"][0] < s["metrics"]["correct"] < s["correct_ci95"][1]
    assert set(s["by_category"]) == set(golden.stats())
    assert all(r.trace_id and len(r.trace_id) == 32 for r in a.records)


async def test_run_with_judge_records_verdicts_and_agreement(golden, retriever):
    gateway, _ = scripted_gateway(lambda r, m: grade_json(True, True))
    judge = Judge(gateway, "scripted:judge")
    run = await run_eval(extractive_target(retriever), golden.sample(10), judge=judge, claims=False)
    assert all(r.value("judge_correct") == 1.0 for r in run.records)
    s = run.summary()
    assert s["judge"] == "scripted:judge"
    assert s["judge_vs_code_agreement"] == s["metrics"]["correct"]


async def test_gate_passes_against_itself(golden, retriever):
    run = await run_eval(extractive_target(retriever), golden)
    result = gate(run, CONFIG, baseline=run)
    assert result.passed, [c for c in result.checks if not c.passed]
    assert "Eval gate ✅" in to_markdown(run, result)


async def test_gate_catches_a_significant_regression(golden, retriever):
    baseline = await run_eval(extractive_target(retriever), golden)
    broken = baseline.model_copy(deep=True)
    flipped = 0
    for r in broken.records:
        s = r.score("correct")
        if s.value == 1.0 and flipped < 10:
            s.value, s.passed = 0.0, False
            flipped += 1
    result = gate(broken, {**CONFIG, "thresholds": {}}, baseline=baseline)
    check = next(c for c in result.checks if c.name == "regression:correct")
    assert not check.passed and "-10 broken" in check.detail


async def test_gate_tolerates_noise(golden, retriever):
    baseline = await run_eval(extractive_target(retriever), golden)
    noisy = baseline.model_copy(deep=True)
    s = next(r for r in noisy.records if r.value("correct") == 1.0).score("correct")
    s.value, s.passed = 0.0, False
    result = gate(noisy, {**CONFIG, "thresholds": {}}, baseline=baseline)
    assert result.passed  # one flipped case is not a significant regression


async def test_gate_refuses_a_changed_golden_set(golden, retriever):
    baseline = await run_eval(extractive_target(retriever), golden)
    other = baseline.model_copy(deep=True)
    other.meta.dataset_fingerprint = "different"
    result = gate(other, CONFIG, baseline=baseline)
    assert not result.passed and "golden set changed" in result.checks[-1].detail


async def test_gate_thresholds(golden, retriever):
    run = await run_eval(extractive_target(retriever), golden)
    result = gate(run, {"thresholds": {"correct": 0.99, "missing_metric": 0.1}})
    failed = {c.name for c in result.checks if not c.passed}
    assert failed == {"correct", "missing_metric"}


async def test_rejudge_and_report(golden, retriever, tmp_path):
    from docvault_evals.report import live_report
    from docvault_evals.runner import rejudge

    sample = golden.sample(8)
    run = await run_eval(extractive_target(retriever), sample, config={"target_spec": "x:qwen-a"})
    lenient, _ = scripted_gateway(lambda r, m: grade_json(True, True))
    strict, _ = scripted_gateway(lambda r, m: grade_json(False, True))
    a = await rejudge(run, Judge(lenient, "scripted:qwen-judge"))
    b = await rejudge(run, Judge(strict, "scripted:llama-judge"))
    assert a.meta.config["rejudged_from"] == run.meta.run_id and a.meta.judge.endswith("qwen-judge")
    assert all(r.value("judge_correct") == 1.0 for r in a.records)
    assert all(r.value("judge_correct") == 0.0 for r in b.records)
    assert [r.output for r in a.records] == [r.output for r in run.records]
    a.save(tmp_path / "a")
    b.save(tmp_path / "b")
    md = live_report([str(tmp_path / "a"), str(tmp_path / "b")])
    assert "## Systems under test" in md and "## Judge vs deterministic checks" in md
    assert "### Self-preference" in md and "+100.0 pts" in md
