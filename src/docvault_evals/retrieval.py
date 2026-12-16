"""In-memory retrieval over the eval corpus: BM25, vectors and Reciprocal Rank Fusion.

DocVault RAG computes the same things in Postgres. Running them in memory keeps the
offline eval suite to one process with no database, while reusing DocVault RAG's
embedders and its RRF implementation, so fusion behaves exactly as in production.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Literal

import numpy as np
from docvault_rag.embeddings import Embedder, HashingEmbedder
from docvault_rag.retrieval.fusion import reciprocal_rank_fusion
from docvault_rag.retrieval.retriever import Hit, SearchResult

from docvault_evals.corpus import Corpus

Mode = Literal["bm25", "vector", "hybrid"]

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
        "much",
        "many",
        "long",
        "there",
        "this",
        "that",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for tf, dl in zip(self.tfs, self.lengths, strict=True):
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            out.append(s)
        return out


class MemoryRetriever:
    def __init__(self, corpus: Corpus, *, embedder: Embedder | None = None) -> None:
        self.corpus = corpus
        self.embedder = embedder or HashingEmbedder()
        texts = [f"{c.context}\n{c.content}" for c in corpus.chunks]
        self.bm25 = BM25(texts)
        self._texts = texts
        self._matrix: np.ndarray | None = None

    async def _vectors(self) -> np.ndarray:
        if self._matrix is None:
            self._matrix = await self.embedder.embed_documents(self._texts)
        return self._matrix

    async def search(self, query: str, *, k: int = 5, mode: Mode = "hybrid") -> SearchResult:
        chunks = self.corpus.chunks
        bm25 = self.bm25.scores(query)
        bm25_rank = [i for i in np.argsort(bm25)[::-1] if bm25[i] > 0]
        rankings: list[list[int]] = []
        if mode in ("bm25", "hybrid"):
            rankings.append(bm25_rank)
        vector_rank: list[int] = []
        if mode in ("vector", "hybrid"):
            q = await self.embedder.embed_query(query)
            sims = (await self._vectors()) @ q
            vector_rank = list(np.argsort(sims)[::-1])
            rankings.append(vector_rank)
        fused = reciprocal_rank_fusion(rankings) if mode == "hybrid" else None
        order = [i for i, _ in fused] if fused else rankings[0]
        b_pos = {i: r for r, i in enumerate(bm25_rank, start=1)}
        v_pos = {i: r for r, i in enumerate(vector_rank, start=1)}
        hits = []
        for rank, i in enumerate(order[:k], start=1):
            hits.append(
                Hit(
                    chunk=chunks[int(i)],
                    score=float(bm25[i]) if mode == "bm25" else 1.0 / rank,
                    bm25_rank=b_pos.get(i),
                    vector_rank=v_pos.get(i),
                    fused_rank=rank if fused else None,
                    # The offline pipeline uses the BM25 score as its relevance signal.
                    rerank_score=float(bm25[i]),
                )
            )
        return SearchResult(query=query, hits=hits, queries=[query])
