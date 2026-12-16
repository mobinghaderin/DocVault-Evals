"""Ragas metrics over a saved run, with the judge model served by LLM Gateway.

Ragas' metrics are LLM pipelines (Faithfulness: extract statements, then NLI-check each
against the contexts; ContextRecall: attribute each reference sentence to the contexts;
ContextPrecision: was each retrieved chunk useful, rank-weighted). Ragas normally calls
OpenAI through Instructor. `GatewayRagasLLM` implements its LLM interface on top of
`Gateway.structured` instead, so the same Claude, OpenAI or local Ollama model that
judges everything else judges here too, with the gateway's retries and cost tracking.

Needs the `ragas` extra: `uv sync --extra ragas`.
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from llm_gateway import ChatRequest, Gateway, Message
from pydantic import BaseModel

from docvault_evals.integrations._sync import run_sync
from docvault_evals.runner import Run
from docvault_evals.scoring import Score

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from ragas.llms.base import InstructorBaseRagasLLM


class GatewayRagasLLM(InstructorBaseRagasLLM):
    def __init__(self, gateway: Gateway, model: str, *, max_tokens: int = 2048) -> None:
        self.gateway = gateway
        self.model = model
        self.max_tokens = max_tokens

    async def agenerate[T: BaseModel](self, prompt: str, response_model: type[T]) -> T:
        request = ChatRequest(messages=[Message.user(prompt)], max_tokens=self.max_tokens)
        result = await self.gateway.structured(
            request, response_model, route=self.model, caller="ragas", max_repairs=1
        )
        return result.output

    def generate[T: BaseModel](self, prompt: str, response_model: type[T]) -> T:
        return run_sync(self.agenerate(prompt, response_model))


async def score_run(
    run: Run, llm: InstructorBaseRagasLLM, *, limit: int | None = None, concurrency: int = 2
) -> dict[str, list[Score]]:
    """Returns case_id -> Ragas scores. Abstentions are skipped (no claims to verify)."""
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    faithfulness = Faithfulness(llm=llm)
    recall = ContextRecall(llm=llm)
    precision = ContextPrecision(llm=llm)
    sem = asyncio.Semaphore(concurrency)
    records = [r for r in run.records if not r.output.abstained and not r.should_abstain]
    records = records[:limit] if limit else records

    async def one(r) -> tuple[str, list[Score]]:
        ctx = [c.text for c in r.output.contexts]
        scores: list[Score] = []
        async with sem:
            for name, call in (
                (
                    "ragas_faithfulness",
                    lambda: faithfulness.ascore(
                        user_input=r.question, response=r.output.answer, retrieved_contexts=ctx
                    ),
                ),
                (
                    "ragas_context_recall",
                    lambda: recall.ascore(
                        user_input=r.question, retrieved_contexts=ctx, reference=r.reference
                    ),
                ),
                (
                    "ragas_context_precision",
                    lambda: precision.ascore(
                        user_input=r.question, reference=r.reference, retrieved_contexts=ctx
                    ),
                ),
            ):
                try:
                    value = float((await call()).value)
                    if math.isnan(value):  # e.g. no statements could be extracted
                        scores.append(Score(name=f"{name}_undefined", value=1.0, source="ragas"))
                    else:
                        scores.append(Score(name=name, value=value, source="ragas"))
                except Exception as exc:  # one failed metric must not sink the run
                    scores.append(
                        Score(
                            name=f"{name}_error", value=1.0, detail=str(exc)[:300], source="ragas"
                        )
                    )
        return r.case_id, scores

    return dict(await asyncio.gather(*(one(r) for r in records)))


def summarize(results: dict[str, list[Score]]) -> dict[str, Any]:
    agg: dict[str, list[float]] = {}
    for scores in results.values():
        for s in scores:
            agg.setdefault(s.name, []).append(s.value)
    return {k: {"mean": round(sum(v) / len(v), 4), "n": len(v)} for k, v in sorted(agg.items())}
