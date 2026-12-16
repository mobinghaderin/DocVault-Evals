"""Model access for systems under test and for judges, through LLM Gateway.

Every model call in this repo goes through the gateway built in Project 3, so evals get
the same retries, timeouts, structured-output repair and cost accounting as production.
This module adds one provider the gateway does not ship: Ollama, for local open-weight
models. That is what lets the live eval workflow run real models in CI with no API keys.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from llm_gateway import ChatRequest, ChatResponse, Gateway
from llm_gateway.context import ContextManager
from llm_gateway.errors import ProviderError
from llm_gateway.providers import AnthropicProvider, EchoProvider, OpenAIProvider, Provider
from llm_gateway.resilience import RetryPolicy
from llm_gateway.tokens import ByteHeuristic, estimate_request
from llm_gateway.types import Role, StopReason, StreamEnd, StreamEvent, TextDelta, Usage

from docvault_evals.config import Settings


class OllamaProvider:
    """Ollama's native /api/chat. Structured output uses its JSON-schema `format`."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        *,
        timeout: float = 300.0,
        num_ctx: int = 8192,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self.num_ctx = num_ctx
        self._estimator = ByteHeuristic()

    async def aclose(self) -> None:
        await self._client.aclose()

    def build_payload(self, request: ChatRequest, *, model: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        for m in request.messages:
            role = "user" if m.role is Role.TOOL else m.role.value
            messages.append({"role": role, "content": m.content})
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            # Greedy decoding with a fixed seed: evals must be repeatable.
            "options": {
                "temperature": 0,
                "seed": 0,
                "num_ctx": self.num_ctx,
                "num_predict": request.max_tokens,
            },
        }
        if request.response_schema is not None:
            payload["format"] = request.response_schema
        return payload

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResponse:
        try:
            resp = await self._client.post(
                "/api/chat", json=self.build_payload(request, model=model)
            )
        except httpx.TimeoutException as exc:
            raise ProviderError("ollama timed out", provider=self.name, retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"ollama unreachable: {exc}", provider=self.name) from exc
        if resp.status_code >= 400:
            raise ProviderError(
                f"ollama {resp.status_code}: {resp.text[:300]}",
                provider=self.name,
                status_code=resp.status_code,
                retryable=resp.status_code >= 500 or resp.status_code == 429,
            )
        data = resp.json()
        done = data.get("done_reason")
        return ChatResponse(
            id=f"ollama_{uuid.uuid4().hex[:12]}",
            provider=self.name,
            model=model,
            text=data.get("message", {}).get("content", ""),
            stop_reason=StopReason.MAX_TOKENS if done == "length" else StopReason.END,
            usage=Usage(
                input_tokens=int(data.get("prompt_eval_count") or 0),
                output_tokens=int(data.get("eval_count") or 0),
            ),
        )

    async def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[StreamEvent]:
        response = await self.complete(request, model=model)
        yield TextDelta(text=response.text)
        yield StreamEnd(response=response)

    async def count_tokens(self, request: ChatRequest, *, model: str) -> int:
        return estimate_request(self._estimator, request)


class ScriptedProvider:
    """Test double: answers from a function of the request. Used by the offline suite."""

    name = "scripted"

    def __init__(self, fn) -> None:
        self.fn = fn
        self.calls: list[ChatRequest] = []

    async def aclose(self) -> None:
        return None

    async def complete(self, request: ChatRequest, *, model: str) -> ChatResponse:
        self.calls.append(request)
        start = time.perf_counter()
        text = self.fn(request, model)
        return ChatResponse(
            id=f"scripted_{len(self.calls)}",
            provider=self.name,
            model=model,
            text=text,
            usage=Usage(input_tokens=100, output_tokens=max(1, len(text) // 4)),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def stream(self, request: ChatRequest, *, model: str) -> AsyncIterator[StreamEvent]:
        response = await self.complete(request, model=model)
        yield TextDelta(text=response.text)
        yield StreamEnd(response=response)

    async def count_tokens(self, request: ChatRequest, *, model: str) -> int:
        return 100


def build_gateway(settings: Settings, extra: dict[str, Provider] | None = None) -> Gateway:
    """A gateway that accepts explicit `provider:model` targets, e.g. `ollama:qwen2.5:3b`."""
    providers: dict[str, Provider] = {
        "echo": EchoProvider(),
        "ollama": OllamaProvider(settings.ollama_url, timeout=settings.provider_timeout_s),
    }
    if settings.anthropic_api_key:
        providers["anthropic"] = AnthropicProvider(
            settings.anthropic_api_key.get_secret_value(), timeout=settings.provider_timeout_s
        )
    if settings.openai_api_key:
        providers["openai"] = OpenAIProvider(
            settings.openai_api_key.get_secret_value(), timeout=settings.provider_timeout_s
        )
    providers.update(extra or {})
    return Gateway(
        providers,
        routes={},
        context=ContextManager(ByteHeuristic(), max_input_tokens=100_000),
        retry=RetryPolicy(max_attempts=3, base_delay=1.0, max_delay=20.0),
        budget_usd_per_day=None,
    )


def model_family(target: str) -> str:
    """`ollama:qwen2.5:3b` -> `qwen`; `anthropic:claude-haiku-5-5` -> `claude`."""
    model = target.split(":", 1)[-1].lower()
    for family in ("claude", "gpt", "qwen", "llama", "gemma", "mistral", "phi", "deepseek"):
        if family in model:
            return family
    return model.split(":")[0]
