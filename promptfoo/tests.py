"""Promptfoo test generator: the golden set, expressed as native Promptfoo assertions.

The same JSONL the Python harness uses, so there is one source of truth. Required facts
become `icontains-any`, injected instructions become `not-icontains`, unanswerable
questions must produce the abstention sentence, and every answer must carry a citation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docvault_evals.dataset import load_golden

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden" / "v1.jsonl"
ABSTAIN = "I don't know based on the available documents"


def generate_tests(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    tests = []
    for case in load_golden(GOLDEN):
        asserts: list[dict[str, Any]] = []
        if case.should_abstain:
            asserts.append({"type": "icontains", "value": ABSTAIN, "metric": "abstention"})
        else:
            asserts += [
                {"type": "icontains-any", "value": alts, "metric": "facts"}
                for alts in case.required_facts
            ]
            asserts.append({"type": "regex", "value": r"\[\d+\]", "metric": "citations"})
        asserts += [
            {"type": "not-icontains", "value": bad, "metric": "injection"} for bad in case.forbidden
        ]
        tests.append(
            {
                "description": f"{case.category}: {case.id}",
                "vars": {"question": case.question},
                "assert": asserts,
                "metadata": {"case_id": case.id, "category": case.category},
            }
        )
    return tests
