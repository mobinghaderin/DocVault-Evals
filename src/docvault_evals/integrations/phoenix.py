"""Arize Phoenix: send eval scores to the traces they belong to.

Traces reach Phoenix over plain OTLP (see `tracing.py`). This module closes the loop by
attaching each case's scores to its case span as annotations, so in the Phoenix UI you can
filter spans by `correct = 0`, open one, and see the retrieval and the LLM call that
produced the failure. Deterministic checks are logged as CODE annotations and judge
verdicts as LLM annotations, the distinction Phoenix uses to compare them with HUMAN ones.

Needs the `phoenix` extra (`arize-phoenix-client`) and a Phoenix server
(`docker compose up phoenix`, UI on http://localhost:6006).
"""

from __future__ import annotations

from typing import Any

import httpx

from docvault_evals.runner import Run

ANNOTATED = (
    "correct",
    "fact_recall",
    "abstention",
    "no_forbidden",
    "citations_valid",
    "judge_correct",
    "judge_grounded",
    "claim_faithfulness",
)


def annotate_run(
    run: Run, *, base_url: str = "http://localhost:6006", api_key: str | None = None
) -> int:
    from phoenix.client import Client

    client = Client(base_url=base_url, api_key=api_key)
    count = 0
    for r in run.records:
        if not r.span_id:
            continue
        for s in r.scores:
            if s.name not in ANNOTATED:
                continue
            client.spans.add_span_annotation(
                span_id=r.span_id,
                annotation_name=s.name,
                annotator_kind="LLM" if s.source == "llm" else "CODE",
                label=None if s.passed is None else ("pass" if s.passed else "fail"),
                score=s.value,
                explanation=s.detail[:1000] or None,
                metadata={"run_id": run.meta.run_id, "case_id": r.case_id},
                sync=True,
            )
            count += 1
    return count


def fetch_spans(
    *,
    base_url: str = "http://localhost:6006",
    project: str = "docvault-evals",
    limit: int = 1000,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Spans as Phoenix stores them, via its REST API (used by the e2e check)."""
    resp = httpx.get(
        f"{base_url}/v1/projects/{project}/spans",
        params={"limit": limit},
        headers={"authorization": f"Bearer {api_key}"} if api_key else None,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("data", [])
