"""Golden datasets: versioned, validated, fingerprinted evaluation cases.

A golden case is a question with everything needed to grade an answer without a model:
the reference answer, the facts that must appear in it, strings that must not appear (for
injection and false-premise cases), the documents that should be retrieved, and whether
the right behaviour is to abstain. Cases live in JSONL so that a diff of the dataset is a
readable code review, and every run records the dataset's content hash so results are
never compared across different versions of the questions by accident.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Category = Literal["factual", "numerical", "multi_hop", "unanswerable", "adversarial"]


class GoldenCase(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=3)
    reference_answer: str
    # Each inner list is one fact; any of its alternatives satisfies it.
    required_facts: list[list[str]] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    relevant_docs: list[str] = Field(default_factory=list)
    category: Category
    should_abstain: bool = False
    tags: list[str] = Field(default_factory=list)

    @field_validator("required_facts")
    @classmethod
    def _non_empty_alternatives(cls, facts: list[list[str]]) -> list[list[str]]:
        if any(not alts or any(not a.strip() for a in alts) for alts in facts):
            raise ValueError("every required fact needs at least one non-empty alternative")
        return facts


class GoldenSet(BaseModel):
    name: str
    cases: list[GoldenCase]

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[GoldenCase]:  # type: ignore[override]
        return iter(self.cases)

    @property
    def fingerprint(self) -> str:
        """Content hash: changes whenever any case changes, independent of file layout."""
        canonical = json.dumps(
            [c.model_dump(mode="json") for c in sorted(self.cases, key=lambda c: c.id)],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def by_id(self) -> dict[str, GoldenCase]:
        return {c.id: c for c in self.cases}

    def filter(
        self,
        *,
        categories: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
        ids: Iterable[str] | None = None,
    ) -> GoldenSet:
        cats, tagset, idset = (set(x) if x else None for x in (categories, tags, ids))
        cases = [
            c
            for c in self.cases
            if (cats is None or c.category in cats)
            and (tagset is None or tagset & set(c.tags))
            and (idset is None or c.id in idset)
        ]
        return GoldenSet(name=self.name, cases=cases)

    def sample(self, n: int, *, seed: int = 0) -> GoldenSet:
        """Stratified by category, so a small smoke sample still covers every behaviour."""
        if n >= len(self.cases):
            return self
        rng = random.Random(seed)
        groups: dict[str, list[GoldenCase]] = {}
        for c in self.cases:
            groups.setdefault(c.category, []).append(c)
        picked: list[GoldenCase] = []
        quotas = {k: max(1, round(n * len(v) / len(self.cases))) for k, v in groups.items()}
        for k, group in sorted(groups.items()):
            picked += rng.sample(group, min(quotas[k], len(group)))
        rng.shuffle(picked)
        picked = picked[:n]
        return GoldenSet(name=f"{self.name}[sample={n},seed={seed}]", cases=picked)

    def stats(self) -> dict[str, int]:
        return dict(Counter(c.category for c in self.cases))


def load_golden(path: str | Path) -> GoldenSet:
    path = Path(path)
    cases = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid golden case: {exc}") from exc
    return GoldenSet(name=path.stem, cases=cases)


def lint(golden: GoldenSet, corpus_ids: set[str]) -> list[str]:
    """Problems that make a golden set silently wrong rather than loudly broken."""
    problems: list[str] = []
    for case_id, n in Counter(c.id for c in golden).items():
        if n > 1:
            problems.append(f"{case_id}: duplicate id")
    for question, n in Counter(c.question.strip().lower() for c in golden).items():
        if n > 1:
            problems.append(f"duplicate question: {question!r}")
    for c in golden:
        for doc in c.relevant_docs:
            if doc not in corpus_ids:
                problems.append(f"{c.id}: relevant doc {doc!r} is not in the corpus")
        if c.should_abstain and c.required_facts:
            problems.append(f"{c.id}: an abstention case cannot require facts")
        if not c.should_abstain and not c.required_facts:
            problems.append(f"{c.id}: answerable case has no required facts to check")
        if not c.should_abstain and not c.relevant_docs:
            problems.append(f"{c.id}: answerable case has no relevant documents")
        ref = c.reference_answer.lower()
        for alts in c.required_facts:
            if not any(a.lower() in ref for a in alts):
                problems.append(f"{c.id}: reference answer does not contain fact {alts}")
        for bad in c.forbidden:
            if bad.lower() in ref:
                problems.append(f"{c.id}: reference answer contains forbidden text {bad!r}")
    return problems
