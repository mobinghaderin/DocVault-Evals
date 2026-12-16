"""DeepEval metrics over a saved run, with the judge model served by LLM Gateway.

DeepEval brings pytest-style LLM test cases and research-backed metrics. Here:
FaithfulnessMetric (truths and claims extracted, contradictions counted),
ContextualRecallMetric (is the reference attributable to the retrieved context) and a
GEval correctness metric (an LLM-written evaluation plan from plain-language criteria).
`GatewayDeepEvalLLM` plugs the gateway in as DeepEval's custom model.

Needs the `deepeval` extra: `uv sync --extra deepeval`.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from llm_gateway import ChatRequest, Gateway, Message
from pydantic import BaseModel

from docvault_evals.integrations._sync import run_sync
from docvault_evals.runner import Run
from docvault_evals.scoring import Score

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")

from deepeval.models import DeepEvalBaseLLM


class GatewayDeepEvalLLM(DeepEvalBaseLLM):
    def __init__(self, gateway: Gateway, model: str, *, max_tokens: int = 2048) -> None:
        self.gateway = gateway
        self.target = model
        self.max_tokens = max_tokens
        super().__init__(model)

    def load_model(self) -> GatewayDeepEvalLLM:
        return self

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None, **_: Any):
        request = ChatRequest(messages=[Message.user(prompt)], max_tokens=self.max_tokens)
        if schema is None:
            response = await self.gateway.chat(request, route=self.target, caller="deepeval")
            return response.text
        result = await self.gateway.structured(
            request, schema, route=self.target, caller="deepeval", max_repairs=1
        )
        return result.output

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **kw: Any):
        return run_sync(self.a_generate(prompt, schema, **kw))

    def get_model_name(self) -> str:
        return f"gateway:{self.target}"


def correctness_metric(model: DeepEvalBaseLLM):
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    return GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output states the key facts of the expected output "
            "(numbers, names, conditions) without contradicting it or adding wrong facts. "
            "If the expected output says the information is unavailable, only a refusal is correct."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=model,
        threshold=0.5,
        async_mode=True,
    )


async def score_run(
    run: Run, model: DeepEvalBaseLLM, *, limit: int | None = None, concurrency: int = 2
) -> dict[str, list[Score]]:
    from deepeval.metrics import ContextualRecallMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    sem = asyncio.Semaphore(concurrency)
    records = run.records[:limit] if limit else run.records

    async def one(r) -> tuple[str, list[Score]]:
        case = LLMTestCase(
            input=r.question,
            actual_output=r.output.answer or "(empty)",
            expected_output=r.reference,
            retrieval_context=[c.text for c in r.output.contexts] or ["(no context)"],
        )
        metrics = [("deepeval_correctness", correctness_metric(model))]
        if not r.should_abstain and not r.output.abstained:
            metrics += [
                ("deepeval_faithfulness", FaithfulnessMetric(model=model, async_mode=True)),
                (
                    "deepeval_contextual_recall",
                    ContextualRecallMetric(model=model, async_mode=True),
                ),
            ]
        scores: list[Score] = []
        async with sem:
            for name, metric in metrics:
                try:
                    await metric.a_measure(case, _show_indicator=False)
                    scores.append(
                        Score(
                            name=name,
                            value=float(metric.score or 0.0),
                            passed=bool(metric.success),
                            detail=metric.reason or "",
                            source="deepeval",
                        )
                    )
                except Exception as exc:
                    scores.append(
                        Score(
                            name=f"{name}_error",
                            value=1.0,
                            detail=str(exc)[:300],
                            source="deepeval",
                        )
                    )
        return r.case_id, scores

    return dict(await asyncio.gather(*(one(r) for r in records)))
