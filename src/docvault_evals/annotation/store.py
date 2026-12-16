"""Annotation storage and queue building.

Labels go to an append-only JSONL file (one line per judgement, latest wins), which is
easy to diff, merge and commit. The queue is built from a saved run and prioritises the
cases where human time is worth the most: where the deterministic checks and the LLM
judge disagree, then failures, then a random sample of passes to catch false passes.
Annotators never see the judge's verdict, so they are not anchored by it.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from docvault_evals.runner import Run

Criterion = Literal["correctness", "groundedness"]


class Annotation(BaseModel):
    item_id: str
    annotator: str = Field(min_length=1, max_length=64)
    criterion: Criterion
    label: bool
    note: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


class QueueItem(BaseModel):
    item_id: str
    case_id: str
    question: str
    reference: str
    answer: str
    contexts: list[str]
    reason: str


class AnnotationStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, annotation: Annotation) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(annotation.model_dump_json() + "\n")

    def all(self) -> list[Annotation]:
        if not self.path.exists():
            return []
        latest: dict[tuple[str, str, str], Annotation] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                a = Annotation.model_validate_json(line)
                latest[(a.item_id, a.annotator, a.criterion)] = a
        return list(latest.values())

    def labels(self, criterion: Criterion) -> dict[str, dict[str, bool]]:
        """item_id -> annotator -> label."""
        out: dict[str, dict[str, bool]] = {}
        for a in self.all():
            if a.criterion == criterion:
                out.setdefault(a.item_id, {})[a.annotator] = a.label
        return out


def build_queue(run: Run, *, size: int = 30, seed: int = 0) -> list[QueueItem]:
    rng = random.Random(seed)
    disagree, failed, passed = [], [], []
    for r in run.records:
        code, judge = r.value("correct"), r.value("judge_correct")
        if judge is not None and code is not None and code != judge:
            disagree.append((r, "code and judge disagree"))
        elif code == 0.0:
            failed.append((r, "failed deterministic checks"))
        else:
            passed.append((r, "random pass (false-pass audit)"))
    rng.shuffle(failed)
    rng.shuffle(passed)
    third = size // 3
    # Disagreements first, then up to a third failures, then passes; top up with failures.
    picked = (disagree + failed[:third] + passed + failed[third:])[:size]
    return [
        QueueItem(
            item_id=f"{run.meta.run_id}:{r.case_id}",
            case_id=r.case_id,
            question=r.question,
            reference=r.reference,
            answer=r.output.answer,
            contexts=[c.text for c in r.output.contexts],
            reason=reason,
        )
        for r, reason in picked
    ]


def save_queue(items: list[QueueItem], path: str | Path) -> None:
    Path(path).write_text("\n".join(i.model_dump_json() for i in items) + "\n")


def load_queue(path: str | Path) -> list[QueueItem]:
    return [
        QueueItem.model_validate(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
