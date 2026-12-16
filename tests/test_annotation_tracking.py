from fastapi.testclient import TestClient

from docvault_evals.annotation import Annotation, AnnotationStore, build_queue
from docvault_evals.annotation.agreement import consensus, inter_annotator, judge_vs_human
from docvault_evals.annotation.app import create_app
from docvault_evals.annotation.store import load_queue, save_queue
from docvault_evals.runner import run_eval
from docvault_evals.targets import extractive_target
from docvault_evals.tracking import Tracker


def test_store_keeps_the_latest_label(tmp_path):
    store = AnnotationStore(tmp_path / "labels.jsonl")
    store.add(Annotation(item_id="i1", annotator="ann", criterion="correctness", label=False))
    store.add(Annotation(item_id="i1", annotator="ann", criterion="correctness", label=True))
    store.add(Annotation(item_id="i1", annotator="bo", criterion="correctness", label=True))
    assert store.labels("correctness") == {"i1": {"ann": True, "bo": True}}


def test_agreement_statistics():
    labels = {
        "a": {"x": True, "y": True},
        "b": {"x": False, "y": False},
        "c": {"x": True, "y": False},
        "d": {"x": False, "y": False},
    }
    report = inter_annotator(labels)
    assert report["pairs"]["x~y"]["percent_agreement"] == 0.75
    assert 0 < report["pairs"]["x~y"]["cohen_kappa"] < 1 and "fleiss_kappa" in report
    assert consensus(labels) == {"a": True, "b": False, "d": False}  # "c" is a tie
    jh = judge_vs_human({"a": True, "b": False, "d": False}, {"a": True, "b": True, "d": False})
    assert jh["judge_false_passes"] == 1 and jh["percent_agreement"] == round(2 / 3, 4)


async def test_queue_prioritises_judge_disagreements(golden, retriever):
    run = await run_eval(extractive_target(retriever), golden)
    disagree = next(r for r in run.records if r.value("correct") == 1.0)
    from docvault_evals.scoring import Score

    disagree.scores.append(Score(name="judge_correct", value=0.0, passed=False))
    queue = build_queue(run, size=10)
    assert queue[0].case_id == disagree.case_id and queue[0].reason.startswith("code and judge")
    assert len(queue) == 10 and len({q.item_id for q in queue}) == 10


async def test_blind_labelling_app(golden, retriever, tmp_path):
    run = await run_eval(extractive_target(retriever), golden.sample(3))
    save_queue(build_queue(run, size=3), tmp_path / "q.jsonl")
    assert len(load_queue(tmp_path / "q.jsonl")) == 3
    client = TestClient(create_app(tmp_path / "q.jsonl", tmp_path / "labels.jsonl", "ann"))
    page = client.get("/")
    assert page.status_code == 200 and "Answer to grade" in page.text
    assert "judge" not in page.text.lower()  # annotators are not anchored by the judge
    first = load_queue(tmp_path / "q.jsonl")[0].item_id
    r = client.post(
        "/label",
        data={"item_id": first, "correctness": "pass", "groundedness": "fail"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert client.get("/progress").json() == {"total": 3, "remaining": 2}
    bad = client.post(
        "/label", data={"item_id": first, "correctness": "maybe", "groundedness": "pass"}
    )
    assert bad.status_code == 422
    labels = AnnotationStore(tmp_path / "labels.jsonl").labels("groundedness")
    assert labels == {first: {"ann": False}}


async def test_tracker_logs_runs_and_case_scores(golden, retriever, tmp_path):
    tracker = Tracker(tmp_path / "t.sqlite")
    run = await run_eval(extractive_target(retriever), golden, name="baseline")
    tracker.log(run, path=tmp_path)
    rows = tracker.runs()
    assert rows[0]["run_id"] == run.meta.run_id
    assert rows[0]["metrics"]["correct"] == run.summary()["metrics"]["correct"]
    assert tracker.case_values(run.meta.run_id, "correct") == run.values("correct")
    tracker.close()
