"""Promptfoo custom provider: runs a DocVault Evals target on one question.

The target comes from the provider's `config.target` (`extractive`, or a gateway
`provider:model` such as `ollama:qwen2.5:1.5b`). The retriever and target are built once
per process and reused across test cases.
"""

from __future__ import annotations

import asyncio
from typing import Any

from docvault_evals.config import Settings
from docvault_evals.corpus import load_corpus
from docvault_evals.retrieval import MemoryRetriever
from docvault_evals.targets import extractive_target, llm_target

_targets: dict[str, Any] = {}
_loop = asyncio.new_event_loop()


def _target(spec: str):
    if spec not in _targets:
        settings = Settings()
        corpus = _loop.run_until_complete(load_corpus(settings.corpus_dir))
        retriever = MemoryRetriever(corpus)
        if spec == "extractive":
            _targets[spec] = extractive_target(retriever)
        else:
            from docvault_evals.llm import build_gateway

            _targets[spec] = llm_target(retriever, build_gateway(settings), spec)
    return _targets[spec]


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    spec = (options.get("config") or {}).get("target", "extractive")
    out = _loop.run_until_complete(_target(spec).run(prompt))
    if out.error:
        return {"error": out.error}
    return {
        "output": out.answer,
        "tokenUsage": {
            "prompt": out.input_tokens,
            "completion": out.output_tokens,
            "total": out.input_tokens + out.output_tokens,
        },
        "cost": out.cost_usd,
        "metadata": {"cited_docs": out.cited_docs, "abstained": out.abstained},
    }
