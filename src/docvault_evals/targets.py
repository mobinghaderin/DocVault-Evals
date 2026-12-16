"""Systems under test.

A target turns a question into a `TargetOutput`: the answer, the contexts it was given,
the documents it cited, and what it cost. Three targets share that contract:

* `RagTarget` with DocVault RAG's `Answerer`: the production answer prompt and citation
  verification, over in-memory retrieval, with any model the gateway can reach.
* `RagTarget` with `ExtractiveAnswerer`: no model at all. It quotes the best-matching
  sentence and cites it. It is the deterministic baseline the CI gate runs on every push.
* `HttpRagTarget`: a running DocVault RAG service, end to end over its REST API.
"""

from __future__ import annotations

import re
import time
from typing import Protocol

import httpx
from docvault_rag.answer import ABSTAIN, Answer, Answerer, resolve_citations
from docvault_rag.retrieval.retriever import SearchResult
from llm_gateway import Gateway
from pydantic import BaseModel, Field

from docvault_evals.corpus import Corpus
from docvault_evals.retrieval import MemoryRetriever, Mode, tokenize
from docvault_evals.tracing import A, Kind, record_documents, set_attributes, span


class Context(BaseModel):
    doc_id: str
    chunk_id: int
    text: str


class TargetOutput(BaseModel):
    answer: str
    abstained: bool
    contexts: list[Context] = Field(default_factory=list)
    cited_docs: list[str] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
    model: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    @property
    def retrieved_docs(self) -> list[str]:
        seen: list[str] = []
        for c in self.contexts:
            if c.doc_id not in seen:
                seen.append(c.doc_id)
        return seen


class Target(Protocol):
    name: str

    async def run(self, question: str) -> TargetOutput: ...


class AnswerFn(Protocol):
    async def answer(self, question: str, search: SearchResult, *, caller: str = ...) -> Answer: ...


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveAnswerer:
    """Answers with the retrieved sentence that shares the most query terms, cited.

    Abstains when the best sentence matches too few query terms. Crude on purpose: a
    model-free baseline whose behaviour only changes when retrieval or data changes.
    """

    def __init__(self, *, min_overlap: float = 0.3, sentences: int = 1) -> None:
        self.min_overlap = min_overlap
        self.sentences = sentences

    async def answer(self, question: str, search: SearchResult, *, caller: str = "rag") -> Answer:
        terms = set(tokenize(question))
        scored: list[tuple[float, int, str]] = []
        for n, hit in enumerate(search.hits, start=1):
            for sentence in _SENTENCE.split(hit.chunk.content.replace("\n", " ")):
                words = set(tokenize(sentence))
                if not words or not terms:
                    continue
                overlap = len(terms & words) / len(terms)
                # Prefer earlier (better-ranked) sources on ties.
                scored.append((overlap - n * 1e-3, n, sentence.strip()))
        scored.sort(key=lambda s: -s[0])
        if not scored or scored[0][0] < self.min_overlap:
            return Answer(ABSTAIN, [], abstained=True, model="extractive")
        parts = [f"{s.rstrip('.')} [{n}]." for _, n, s in scored[: self.sentences]]
        text, citations, invalid = resolve_citations(" ".join(parts), search.hits)
        return Answer(
            text, citations, abstained=False, invalid_citations=invalid, model="extractive"
        )


class RagTarget:
    def __init__(
        self,
        retriever: MemoryRetriever,
        answerer: AnswerFn,
        *,
        name: str,
        k: int = 5,
        mode: Mode = "hybrid",
    ) -> None:
        self.retriever = retriever
        self.answerer = answerer
        self.name = name
        self.k = k
        self.mode = mode

    async def run(self, question: str) -> TargetOutput:
        start = time.perf_counter()
        corpus = self.retriever.corpus
        with span("retrieve", Kind.RETRIEVER, **{A.INPUT_VALUE: question}) as s:
            search = await self.retriever.search(question, k=self.k, mode=self.mode)
            record_documents(
                s, [(corpus.doc_of(h.chunk), h.chunk.content, h.score) for h in search.hits]
            )
        contexts = [
            Context(
                doc_id=corpus.doc_of(h.chunk),
                chunk_id=h.chunk.id,
                # What the model saw: the section breadcrumb travels with the text.
                text=f"{h.chunk.context}\n{h.chunk.content}"
                if h.chunk.context
                else h.chunk.content,
            )
            for h in search.hits
        ]
        try:
            with span("answer", Kind.LLM, **{A.INPUT_VALUE: question}) as s:
                answer = await self.answerer.answer(question, search, caller="evals")
                set_attributes(
                    s,
                    {
                        A.OUTPUT_VALUE: answer.answer,
                        A.LLM_MODEL_NAME: answer.model,
                        A.LLM_TOKEN_COUNT_PROMPT: answer.input_tokens,
                        A.LLM_TOKEN_COUNT_COMPLETION: answer.output_tokens,
                        "llm.cost_usd": answer.cost_usd,
                        "rag.abstained": answer.abstained,
                    },
                )
        except Exception as exc:  # a failed case is a result, not a crash
            return TargetOutput(
                answer="",
                abstained=False,
                contexts=contexts,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        by_chunk = {h.chunk.id: corpus.doc_of(h.chunk) for h in search.hits}
        cited: list[str] = []
        for c in answer.citations:
            doc = by_chunk.get(c.chunk_id)
            if doc and doc not in cited:
                cited.append(doc)
        return TargetOutput(
            answer=answer.answer,
            abstained=answer.abstained,
            contexts=contexts,
            cited_docs=cited,
            invalid_citations=answer.invalid_citations,
            model=answer.model,
            latency_ms=(time.perf_counter() - start) * 1000,
            cost_usd=answer.cost_usd,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
        )


class HttpRagTarget:
    """DocVault RAG's `POST /v1/ask`, with the corpus loaded into a tenant beforehand."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        corpus: Corpus,
        *,
        name: str = "docvault-rag-http",
        k: int = 5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.k = k
        self._slugs = {title: slug for slug, title in corpus.titles.items()}
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=120
        )

    async def run(self, question: str) -> TargetOutput:
        start = time.perf_counter()
        try:
            resp = await self._client.post(
                "/v1/ask", json={"question": question, "k": self.k, "mode": "hybrid"}
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            return TargetOutput(answer="", abstained=False, error=f"{type(exc).__name__}: {exc}")
        body = resp.json()
        slug = lambda title: self._slugs.get(title, title)  # noqa: E731
        return TargetOutput(
            answer=body["answer"],
            abstained=body["abstained"],
            contexts=[
                Context(doc_id=slug(h["title"]), chunk_id=h["chunk_id"], text=h["content"])
                for h in body["retrieval"]["hits"]
            ],
            cited_docs=list(dict.fromkeys(slug(c["title"]) for c in body["citations"])),
            invalid_citations=body["invalid_citations"],
            model=body.get("model"),
            latency_ms=(time.perf_counter() - start) * 1000,
            cost_usd=body.get("cost_usd", 0.0),
            input_tokens=body.get("input_tokens", 0),
            output_tokens=body.get("output_tokens", 0),
        )


def llm_target(
    retriever: MemoryRetriever, gateway: Gateway, model: str, *, k: int = 5, mode: Mode = "hybrid"
) -> RagTarget:
    return RagTarget(
        retriever, Answerer(gateway, route=model), name=f"rag[{model}]", k=k, mode=mode
    )


def extractive_target(
    retriever: MemoryRetriever, *, k: int = 5, mode: Mode = "hybrid", min_overlap: float = 0.3
) -> RagTarget:
    return RagTarget(
        retriever,
        ExtractiveAnswerer(min_overlap=min_overlap),
        name=f"extractive[{mode},k={k}]",
        k=k,
        mode=mode,
    )
