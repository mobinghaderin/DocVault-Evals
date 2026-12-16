from __future__ import annotations

from pydantic import BaseModel


class Score(BaseModel):
    """One metric on one case. `passed` is None for metrics with no pass/fail meaning."""

    name: str
    value: float
    passed: bool | None = None
    detail: str = ""
    source: str = "code"  # code | llm | human | ragas | deepeval
