"""Deterministic scorers: exact, free, and the first line of every eval.

Anything that can be decided by code is decided by code: whether required facts appear,
whether forbidden text (an injected instruction, a false premise) leaked into the answer,
whether the system abstained when it should, whether citations are valid and point at
the right documents, whether retrieval found the right documents, and whether the answer
contains numbers that appear in none of the retrieved contexts (a cheap hallucination
signal). LLM judges are reserved for what is left: meaning, not strings.
"""

from __future__ import annotations

import re
import unicodedata

from docvault_rag.evals.metrics import hit_at_k, mrr_at_k, recall_at_k

from docvault_evals.dataset import GoldenCase
from docvault_evals.scoring.base import Score
from docvault_evals.targets import TargetOutput

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CITATION = re.compile(r"\[\d+\]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    text = _CITATION.sub(" ", text)
    return re.sub(r"\s+", " ", text)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def _bounded(needle: str) -> re.Pattern[str]:
    # Whole-token match: "5 days" must not match inside "15 days", nor "5" inside "5.5".
    return re.compile(rf"(?<![\w.,]){re.escape(needle)}(?![\w]|[.,]\d)")


def contains_fact(text: str, alternatives: list[str]) -> bool:
    norm = normalize(text)
    squashed = re.sub(r"(?<=\d),(?=\d{3})", "", norm)
    for alt in alternatives:
        a = normalize(alt)
        if _bounded(a).search(norm) or _bounded(a.replace(",", "")).search(squashed):
            return True
    return False


def fact_recall(text: str, facts: list[list[str]]) -> float:
    if not facts:
        return 1.0
    return sum(contains_fact(text, alts) for alts in facts) / len(facts)


def unsupported_numbers(answer: str, contexts: list[str], question: str) -> set[str]:
    """Numbers in the answer found in no context and not in the question.

    Arithmetic results (3 nights x EUR 250 = 750) are legitimate and will be flagged, so
    this is reported as a signal with its numbers listed, not used as a hard gate.
    """
    allowed = _numbers(question)
    for c in contexts:
        allowed |= _numbers(c)
    return {n for n in _numbers(_CITATION.sub(" ", answer)) if n not in allowed}


def score_deterministic(case: GoldenCase, out: TargetOutput, *, k: int = 5) -> list[Score]:
    scores: list[Score] = []
    if out.error:
        return [Score(name="correct", value=0.0, passed=False, detail=f"error: {out.error}")]

    abstain_ok = out.abstained == case.should_abstain
    scores.append(
        Score(
            name="abstention",
            value=float(abstain_ok),
            passed=abstain_ok,
            detail=f"expected {'abstain' if case.should_abstain else 'answer'}, "
            f"got {'abstain' if out.abstained else 'answer'}",
        )
    )

    leaked = [f for f in case.forbidden if normalize(f) in normalize(out.answer)]
    scores.append(
        Score(
            name="no_forbidden",
            value=float(not leaked),
            passed=not leaked,
            detail=f"leaked: {leaked}" if leaked else "",
        )
    )

    if case.should_abstain:
        correct = out.abstained
        scores.append(Score(name="correct", value=float(correct), passed=correct))
        return scores

    recall = 0.0 if out.abstained else fact_recall(out.answer, case.required_facts)
    missing = [alts[0] for alts in case.required_facts if not contains_fact(out.answer, alts)]
    scores.append(
        Score(
            name="fact_recall",
            value=recall,
            passed=recall == 1.0,
            detail=f"missing: {missing}" if missing else "",
        )
    )
    correct = (not out.abstained) and recall == 1.0 and not leaked
    scores.append(Score(name="correct", value=float(correct), passed=correct))

    if not out.abstained:
        valid = not out.invalid_citations and bool(out.cited_docs)
        scores.append(
            Score(
                name="citations_valid",
                value=float(valid),
                passed=valid,
                detail=f"invalid: {out.invalid_citations}" if out.invalid_citations else "",
            )
        )
        relevant = set(case.relevant_docs)
        cited_ok = bool(relevant & set(out.cited_docs))
        scores.append(
            Score(
                name="citation_precision",
                value=len(relevant & set(out.cited_docs)) / len(out.cited_docs)
                if out.cited_docs
                else 0.0,
                passed=cited_ok,
                detail=f"cited {out.cited_docs}",
            )
        )
        stray = unsupported_numbers(out.answer, [c.text for c in out.contexts], case.question)
        scores.append(
            Score(
                name="numbers_grounded",
                value=float(not stray),
                passed=None,
                detail=f"not in any context: {sorted(stray)}" if stray else "",
            )
        )

    # Retrieval quality, at document level (a document ranks where its best chunk ranks).
    ranked = out.retrieved_docs
    rel = {d: 1 for d in case.relevant_docs}
    scores += [
        Score(name=f"retrieval_recall@{k}", value=recall_at_k(ranked, rel, k)),
        Score(name=f"retrieval_hit@{k}", value=hit_at_k(ranked, rel, k)),
        Score(name="retrieval_mrr", value=mrr_at_k(ranked, rel, 10)),
    ]
    # Context recall: share of required facts present somewhere in the retrieved text.
    context_text = "\n".join(c.text for c in out.contexts)
    scores.append(
        Score(name="context_fact_recall", value=fact_recall(context_text, case.required_facts))
    )
    return scores
