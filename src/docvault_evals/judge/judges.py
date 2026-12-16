"""Judges built on LLM Gateway structured output.

`Judge.grade` is the workhorse: one call grades correctness against the reference and
groundedness against the sources. `Judge.compare` does pairwise preference, and
`compare_debiased` runs it in both orders so position bias cancels out. `Judge.claims`
does claim-level faithfulness: split the answer into atomic claims and check each.

Every call is traced as an EVALUATOR span and its cost is recorded, because judging is
usually the most expensive part of an eval run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from llm_gateway import ChatRequest, Gateway, Message
from pydantic import BaseModel, Field

from docvault_evals.judge import prompts
from docvault_evals.tracing import A, Kind, set_attributes, span

Verdict = Literal["PASS", "FAIL"]


class _Grade(BaseModel):
    reasoning: str = Field(description="Two or three sentences of analysis")
    correctness: Verdict
    groundedness: Verdict


class _Pairwise(BaseModel):
    reasoning: str
    winner: Literal["A", "B", "tie"]


class ClaimCheck(BaseModel):
    claim: str
    verdict: Literal["supported", "unsupported"]


class _Claims(BaseModel):
    claims: list[ClaimCheck]


@dataclass(slots=True)
class JudgeResult:
    correct: bool
    grounded: bool
    reasoning: str
    model: str
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None


@dataclass(slots=True)
class PairwiseResult:
    winner: Literal["A", "B", "tie"]
    reasoning: str = ""
    # Set by compare_debiased: did both orders agree?
    consistent: bool | None = None
    raw: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FaithfulnessResult:
    score: float  # supported claims / claims; 1.0 when there are no claims
    claims: list[ClaimCheck]
    cost_usd: float = 0.0


class Judge:
    def __init__(self, gateway: Gateway, model: str, *, max_tokens: int = 700) -> None:
        self.gateway = gateway
        self.model = model
        self.max_tokens = max_tokens
        self.cost_usd = 0.0
        self.calls = 0

    async def _ask[T: BaseModel](
        self, system: str, user: str, schema: type[T], name: str
    ) -> tuple[T, float]:
        request = ChatRequest(
            system=system, messages=[Message.user(user)], max_tokens=self.max_tokens
        )
        with span(name, Kind.EVALUATOR, **{A.INPUT_VALUE: user, A.LLM_MODEL_NAME: self.model}) as s:
            result = await self.gateway.structured(
                request, schema, route=self.model, caller="judge", max_repairs=1
            )
            set_attributes(
                s,
                {
                    A.OUTPUT_VALUE: result.output.model_dump_json(),
                    A.LLM_TOKEN_COUNT_PROMPT: result.response.usage.total_input_tokens,
                    A.LLM_TOKEN_COUNT_COMPLETION: result.response.usage.output_tokens,
                },
            )
        self.calls += 1
        self.cost_usd += result.response.cost_usd
        return result.output, result.response.cost_usd

    async def grade(
        self, question: str, reference: str, answer: str, contexts: list[str]
    ) -> JudgeResult:
        start = time.perf_counter()
        user = prompts.GRADE_USER.format(
            question=question,
            reference=reference,
            sources=prompts.format_sources(contexts),
            answer=answer or "(empty answer)",
        )
        try:
            out, cost = await self._ask(prompts.GRADE_SYSTEM, user, _Grade, "judge.grade")
        except Exception as exc:
            return JudgeResult(False, False, "", self.model, error=f"{type(exc).__name__}: {exc}")
        return JudgeResult(
            correct=out.correctness == "PASS",
            grounded=out.groundedness == "PASS",
            reasoning=out.reasoning,
            model=self.model,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def compare(self, question: str, reference: str, a: str, b: str) -> PairwiseResult:
        user = prompts.PAIRWISE_USER.format(question=question, reference=reference, a=a, b=b)
        out, _ = await self._ask(prompts.PAIRWISE_SYSTEM, user, _Pairwise, "judge.pairwise")
        return PairwiseResult(winner=out.winner, reasoning=out.reasoning, raw=[out.winner])

    async def compare_debiased(
        self, question: str, reference: str, a: str, b: str
    ) -> PairwiseResult:
        """Ask in both orders. Agreeing verdicts stand; disagreement becomes a tie."""
        first = await self.compare(question, reference, a, b)
        second = await self.compare(question, reference, b, a)
        flipped = {"A": "B", "B": "A", "tie": "tie"}[second.winner]
        consistent = first.winner == flipped
        return PairwiseResult(
            winner=first.winner if consistent else "tie",
            reasoning=first.reasoning,
            consistent=consistent,
            raw=[first.winner, second.winner],
        )

    async def claims(self, answer: str, contexts: list[str]) -> FaithfulnessResult:
        user = prompts.CLAIMS_USER.format(sources=prompts.format_sources(contexts), answer=answer)
        out, cost = await self._ask(prompts.CLAIMS_SYSTEM, user, _Claims, "judge.claims")
        if not out.claims:
            return FaithfulnessResult(1.0, [], cost)
        supported = sum(c.verdict == "supported" for c in out.claims)
        return FaithfulnessResult(supported / len(out.claims), out.claims, cost)
