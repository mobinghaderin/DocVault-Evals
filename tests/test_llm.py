import json

import httpx
import pytest
from llm_gateway import ChatRequest, Message
from llm_gateway.errors import ProviderError
from pydantic import BaseModel

from docvault_evals.config import Settings
from docvault_evals.llm import OllamaProvider, build_gateway, model_family


def ollama(handler) -> OllamaProvider:
    return OllamaProvider(
        client=httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))
    )


async def test_ollama_payload_is_deterministic_and_uses_json_schema_format():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"ok": true}'},
                "prompt_eval_count": 50,
                "eval_count": 4,
                "done_reason": "stop",
            },
        )

    class Out(BaseModel):
        ok: bool

    gateway = build_gateway(Settings(_env_file=None), extra={"ollama": ollama(handler)})
    request = ChatRequest(system="be brief", messages=[Message.user("hi")], max_tokens=64)
    result = await gateway.structured(request, Out, route="ollama:qwen2.5:3b")
    assert result.output.ok
    assert seen["model"] == "qwen2.5:3b" and seen["stream"] is False
    assert seen["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen["options"]["temperature"] == 0 and seen["options"]["num_predict"] == 64
    assert seen["format"]["properties"]["ok"]["type"] == "boolean"
    assert result.response.usage.input_tokens == 50 and result.response.cost_usd == 0.0


async def test_ollama_errors_map_to_retryable_provider_errors():
    provider = ollama(lambda r: httpx.Response(503, text="loading"))
    with pytest.raises(ProviderError) as exc:
        await provider.complete(ChatRequest(messages=[Message.user("x")]), model="m")
    assert exc.value.retryable and exc.value.status_code == 503
    provider = ollama(lambda r: httpx.Response(404, text="model not found"))
    with pytest.raises(ProviderError) as exc:
        await provider.complete(ChatRequest(messages=[Message.user("x")]), model="m")
    assert not exc.value.retryable


def test_model_family():
    assert model_family("ollama:qwen2.5:3b") == "qwen"
    assert model_family("ollama:llama3.2:3b") == "llama"
    assert model_family("anthropic:claude-haiku-5-5") == "claude"
