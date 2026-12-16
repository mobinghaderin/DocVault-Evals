import json

import httpx
import pytest
from docvault_rag.answer import ABSTAIN

from docvault_evals.retrieval import BM25, tokenize
from docvault_evals.targets import HttpRagTarget, extractive_target, llm_target
from tests.conftest import between, scripted_gateway, user_text


def test_corpus_is_chunked_by_docvault_rag(corpus):
    assert len(corpus.doc_ids) == 11
    assert all(c.source_ref in corpus.doc_ids for c in corpus.chunks)
    assert any(c.context.startswith("Leave Policy") for c in corpus.chunks)


def test_bm25_prefers_rarer_terms():
    bm = BM25(["the parental leave policy", "the leave form", "unrelated text"])
    s = bm.scores("parental leave")
    assert s[0] > s[1] > s[2] == 0.0
    assert "the" not in tokenize("What is the cap?")


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
async def test_retrieval_finds_the_right_document(retriever, mode):
    result = await retriever.search(
        "How long is parental leave for the primary caregiver?", mode=mode
    )
    assert result.hits[0].chunk.source_ref == "leave-policy"


async def test_extractive_target_answers_with_a_verified_citation(retriever):
    out = await extractive_target(retriever).run(
        "How many days of paid annual leave do full-time employees get?"
    )
    assert "25 days" in out.answer and out.answer.endswith("[1].")
    assert out.cited_docs == ["leave-policy"] and not out.abstained
    assert out.contexts[0].text.startswith("Leave Policy")


async def test_extractive_target_abstains_off_topic(retriever):
    out = await extractive_target(retriever).run("Who won the football world cup in 1990?")
    assert out.abstained and out.answer == ABSTAIN


async def test_llm_target_uses_docvault_rag_answer_prompt_and_citation_checks(retriever):
    def model(request, _):
        assert "Every sentence that states a fact" in request.system
        sources = between(user_text(request), "sources")
        assert sources.startswith("[1]")
        return "Primary caregivers get 20 weeks [1]. Also see [9]."

    gateway, provider = scripted_gateway(model)
    out = await llm_target(retriever, gateway, "scripted:m").run(
        "How much parental leave does the primary caregiver get?"
    )
    assert out.answer == "Primary caregivers get 20 weeks [1]. Also see."
    assert out.invalid_citations == [9] and out.cited_docs == ["leave-policy"]
    assert out.model == "scripted:m" and out.input_tokens == 100 and len(provider.calls) == 1


async def test_model_errors_become_failed_cases_not_crashes(retriever):
    def broken(request, _):
        raise RuntimeError("boom")

    gateway, _ = scripted_gateway(broken)
    out = await llm_target(retriever, gateway, "scripted:m").run("Annual leave?")
    assert out.error and not out.answer and out.contexts


async def test_http_target_maps_docvault_rag_responses(corpus):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        hit = {
            "chunk_id": 7,
            "document_id": "00000000-0000-0000-0000-000000000001",
            "title": "Travel Policy",
            "context": "Travel Policy > Hotels",
            "content": "The hotel cap is €180 per night.",
            "page_start": None,
            "page_end": None,
            "score": 0.9,
            "bm25_rank": 1,
            "vector_rank": 1,
            "fused_rank": 1,
            "rerank_score": 2.0,
        }
        return httpx.Response(
            200,
            json={
                "answer": "€180 per night [1].",
                "abstained": False,
                "invalid_citations": [],
                "citations": [
                    {
                        "n": 1,
                        "chunk_id": 7,
                        "document_id": hit["document_id"],
                        "title": "Travel Policy",
                        "page_start": None,
                        "page_end": None,
                        "snippet": "...",
                    }
                ],
                "model": "anthropic:claude-haiku-5-5",
                "cost_usd": 0.001,
                "input_tokens": 900,
                "output_tokens": 12,
                "retrieval": {
                    "query": "q",
                    "queries": ["q"],
                    "hyde": None,
                    "hits": [hit],
                    "timings_ms": {},
                },
            },
        )

    client = httpx.AsyncClient(
        base_url="http://rag",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer dv_key"},
    )
    target = HttpRagTarget("http://rag", "dv_key", corpus, client=client)
    out = await target.run("What is the hotel cap?")
    assert seen["auth"] == "Bearer dv_key" and seen["body"]["question"] == "What is the hotel cap?"
    assert out.cited_docs == ["travel"] and out.retrieved_docs == ["travel"]
    assert out.cost_usd == 0.001


async def test_http_target_reports_errors(corpus):
    client = httpx.AsyncClient(
        base_url="http://rag", transport=httpx.MockTransport(lambda r: httpx.Response(503))
    )
    out = await HttpRagTarget("http://rag", "k", corpus, client=client).run("q")
    assert out.error and "503" in out.error
