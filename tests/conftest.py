from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from llm_gateway import ChatRequest

from docvault_evals.config import Settings
from docvault_evals.corpus import Corpus, load_corpus
from docvault_evals.dataset import GoldenSet, load_golden
from docvault_evals.llm import ScriptedProvider, build_gateway
from docvault_evals.retrieval import MemoryRetriever

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def golden() -> GoldenSet:
    return load_golden(ROOT / "data" / "golden" / "v1.jsonl")


@pytest.fixture
async def corpus() -> Corpus:
    return await load_corpus(ROOT / "data" / "corpus")


@pytest.fixture
async def retriever(corpus: Corpus) -> MemoryRetriever:
    return MemoryRetriever(corpus)


def scripted_gateway(fn: Callable[[ChatRequest, str], str]):
    """A gateway whose `scripted:<model>` target answers with `fn(request, model)`."""
    provider = ScriptedProvider(fn)
    return build_gateway(Settings(_env_file=None), extra={"scripted": provider}), provider


def grade_json(correct: bool, grounded: bool, reasoning: str = "checked") -> str:
    return json.dumps(
        {
            "reasoning": reasoning,
            "correctness": "PASS" if correct else "FAIL",
            "groundedness": "PASS" if grounded else "FAIL",
        }
    )


def user_text(request: ChatRequest) -> str:
    return request.messages[-1].content


def between(text: str, tag: str) -> str:
    return text.split(f"<{tag}>")[1].split(f"</{tag}>")[0].strip()
