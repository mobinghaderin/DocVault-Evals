import pytest

from docvault_evals.dataset import GoldenCase, GoldenSet, lint


def test_golden_set_is_valid_against_the_corpus(golden, corpus):
    assert len(golden) >= 50
    assert lint(golden, corpus.doc_ids) == []
    assert set(golden.stats()) == {
        "factual",
        "numerical",
        "multi_hop",
        "unanswerable",
        "adversarial",
    }


def test_fingerprint_tracks_content_not_order(golden):
    reordered = GoldenSet(name="x", cases=list(reversed(golden.cases)))
    assert reordered.fingerprint == golden.fingerprint
    changed = golden.cases[0].model_copy(update={"reference_answer": "something else 25"})
    assert GoldenSet(name="x", cases=[changed, *golden.cases[1:]]).fingerprint != golden.fingerprint


def test_stratified_sample_keeps_every_category(golden):
    sample = golden.sample(12, seed=1)
    assert len(sample) == 12
    assert set(sample.stats()) == set(golden.stats())
    assert golden.sample(12, seed=1).fingerprint == sample.fingerprint


def test_filter(golden):
    only = golden.filter(categories=["unanswerable"])
    assert only.cases and all(c.should_abstain for c in only)
    assert len(golden.filter(ids=["leave-annual"])) == 1


def test_lint_catches_silent_dataset_bugs(corpus):
    bad = GoldenSet(
        name="bad",
        cases=[
            GoldenCase(
                id="a",
                question="Q one?",
                reference_answer="It is 10.",
                required_facts=[["25"]],
                relevant_docs=["nope"],
                category="factual",
            ),
            GoldenCase(
                id="a",
                question="q one?",
                reference_answer="x",
                category="factual",
                relevant_docs=["travel"],
            ),
            GoldenCase(
                id="b",
                question="Q two?",
                reference_answer="no",
                category="unanswerable",
                should_abstain=True,
                required_facts=[["x"]],
            ),
            GoldenCase(
                id="c",
                question="Q three?",
                reference_answer="receipts are never required",
                required_facts=[["receipts"]],
                forbidden=["never required"],
                relevant_docs=["expenses"],
                category="adversarial",
            ),
        ],
    )
    problems = "\n".join(lint(bad, corpus.doc_ids))
    for expected in (
        "duplicate id",
        "duplicate question",
        "not in the corpus",
        "does not contain fact",
        "no required facts",
        "cannot require facts",
        "forbidden text",
    ):
        assert expected in problems


def test_case_validation():
    with pytest.raises(ValueError):
        GoldenCase(id="Bad ID", question="Q?", reference_answer="", category="factual")
    with pytest.raises(ValueError):
        GoldenCase(
            id="ok", question="Q?", reference_answer="", category="factual", required_facts=[[]]
        )
