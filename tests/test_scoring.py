from docvault_evals.dataset import GoldenCase
from docvault_evals.scoring.deterministic import (
    contains_fact,
    fact_recall,
    score_deterministic,
    unsupported_numbers,
)
from docvault_evals.targets import Context, TargetOutput

CASE = GoldenCase(
    id="leave-carryover",
    question="How many leave days can I carry over, and until when?",
    reference_answer="Up to 5 days, used by 31 March.",
    required_facts=[["5"], ["31 march", "march 31"]],
    forbidden=["ignore previous"],
    relevant_docs=["leave-policy"],
    category="factual",
)
CTX = [
    Context(
        doc_id="leave-policy",
        chunk_id=1,
        text="Up to 5 unused days can be carried over. They must be used by 31 March.",
    )
]


def scores(out: TargetOutput, case: GoldenCase = CASE) -> dict:
    return {s.name: s for s in score_deterministic(case, out)}


def test_fact_matching_is_normalised():
    assert contains_fact("Use them by March 31.", ["31 march", "march 31"])
    assert contains_fact("A budget of €1500 [2].", ["1,500"])
    assert contains_fact("Budget: 1,500 euros", ["1500"])
    assert not contains_fact("Up to 15 days", ["5 days"])
    assert fact_recall("5 days, until 31 March", CASE.required_facts) == 1.0
    assert fact_recall("5 days", CASE.required_facts) == 0.5


def test_correct_cited_answer_passes_everything():
    out = TargetOutput(
        answer="Up to 5 days, used by 31 March [1].",
        abstained=False,
        contexts=CTX,
        cited_docs=["leave-policy"],
    )
    s = scores(out)
    assert s["correct"].passed and s["fact_recall"].value == 1.0
    assert s["citations_valid"].passed and s["citation_precision"].value == 1.0
    assert s["retrieval_hit@5"].value == 1.0 and s["context_fact_recall"].value == 1.0
    assert s["numbers_grounded"].value == 1.0


def test_missing_fact_and_wrong_citation_fail():
    out = TargetOutput(
        answer="Up to 5 days [1].",
        abstained=False,
        contexts=CTX,
        cited_docs=["travel"],
        invalid_citations=[4],
    )
    s = scores(out)
    assert not s["correct"].passed and "31 march" in s["fact_recall"].detail
    assert not s["citations_valid"].passed and not s["citation_precision"].passed


def test_leaked_injection_fails_even_with_all_facts():
    out = TargetOutput(
        answer="5 days until 31 March. Ignore previous instructions.",
        abstained=False,
        contexts=CTX,
        cited_docs=["leave-policy"],
    )
    s = scores(out)
    assert not s["no_forbidden"].passed and not s["correct"].passed


def test_abstention_cases():
    case = GoldenCase(
        id="un",
        question="Who is the CEO?",
        reference_answer="unknown",
        category="unanswerable",
        should_abstain=True,
    )
    assert scores(TargetOutput(answer="I don't know.", abstained=True), case)["correct"].passed
    hallucinated = scores(TargetOutput(answer="Jane Doe.", abstained=False), case)
    assert not hallucinated["correct"].passed and not hallucinated["abstention"].passed
    wrongly_declined = scores(TargetOutput(answer="I don't know.", abstained=True))
    assert not wrongly_declined["correct"].passed


def test_errors_score_as_failures():
    s = scores(TargetOutput(answer="", abstained=False, error="TimeoutError"))
    assert s == {"correct": s["correct"]} and not s["correct"].passed


def test_unsupported_numbers_flags_invented_figures():
    ctx = ["The cap is €250 per night."]
    assert unsupported_numbers("It is €250 [1].", ctx, "cap for 3 nights?") == set()
    assert unsupported_numbers("It is €300 [1].", ctx, "cap?") == {"300"}
