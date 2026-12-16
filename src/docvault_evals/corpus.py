"""The evaluation corpus, parsed and chunked by DocVault RAG's own ingestion code.

Using the production parser and chunker (not a re-implementation) means a chunking change
in DocVault RAG shows up in these evals the moment the dependency is bumped.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from docvault_rag.ingest.chunking import ChunkingConfig, chunk_document
from docvault_rag.ingest.parsers import parse_markdown
from docvault_rag.store import ChunkRecord

_NAMESPACE = uuid.UUID("6f1c2f9e-3a51-4d1e-9a3e-0b5d7c8e9f10")


@dataclass(slots=True)
class Corpus:
    chunks: list[ChunkRecord]
    titles: dict[str, str]  # doc slug -> title

    @property
    def doc_ids(self) -> set[str]:
        return set(self.titles)

    def doc_of(self, chunk: ChunkRecord) -> str:
        return chunk.source_ref


def doc_uuid(slug: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, slug)


async def load_corpus(directory: str | Path, *, chunking: ChunkingConfig | None = None) -> Corpus:
    chunking = chunking or ChunkingConfig(strategy="structure", max_tokens=160, overlap_tokens=16)
    chunks: list[ChunkRecord] = []
    titles: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.md")):
        slug = path.stem
        parsed = parse_markdown(path.read_text(encoding="utf-8"), slug)
        titles[slug] = parsed.title
        for piece in await chunk_document(parsed, chunking):
            chunks.append(
                ChunkRecord(
                    id=len(chunks) + 1,
                    document_id=doc_uuid(slug),
                    title=parsed.title,
                    source="eval-corpus",
                    source_ref=slug,
                    ordinal=piece.ordinal,
                    context=piece.context,
                    content=piece.content,
                    page_start=piece.page_start,
                    page_end=piece.page_end,
                )
            )
    if not chunks:
        raise ValueError(f"no markdown documents found in {directory}")
    return Corpus(chunks=chunks, titles=titles)
