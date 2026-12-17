"""RAG over pgvector: embed with Voyage (plain httpx + retries), search with cosine distance."""

from typing import Literal

import httpx
import numpy as np
from psycopg_pool import AsyncConnectionPool

from app.config import Settings
from app.http import with_retries

VOYAGE_URL = "https://api.voyageai.com/v1/embeddings"


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking. Simple on purpose - tune per customer corpus."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= max_chars:
            current = f"{current}\n\n{p}" if current else p
            continue
        if current:
            chunks.append(current)
        # Very long paragraph: hard-split with overlap
        while len(p) > max_chars:
            chunks.append(p[:max_chars])
            p = p[max_chars - overlap :]
        current = p
    if current:
        chunks.append(current)
    return chunks


class Retriever:
    def __init__(self, pool: AsyncConnectionPool, http: httpx.AsyncClient, settings: Settings):
        self.pool = pool
        self.http = http
        self.s = settings

    @with_retries
    async def embed(
        self, texts: list[str], input_type: Literal["query", "document"]
    ) -> list[list[float]]:
        r = await self.http.post(
            VOYAGE_URL,
            headers={"Authorization": f"Bearer {self.s.voyage_api_key}"},
            json={"input": texts, "model": self.s.embedding_model, "input_type": input_type},
        )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    async def search(self, query: str, k: int) -> list[dict]:
        [vec] = await self.embed([query], "query")
        v = np.array(vec, dtype=np.float32)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """SELECT source, content, 1 - (embedding <=> %s) AS score
                   FROM documents ORDER BY embedding <=> %s LIMIT %s""",
                (v, v, k),
            )
            rows = await cur.fetchall()
        return [{"source": s, "content": c, "score": round(float(sc), 3)} for s, c, sc in rows]

    async def add_documents(self, docs: list[tuple[str, str]], batch_size: int = 64) -> int:
        """docs = [(source, content)]. Embeds in batches and inserts."""
        inserted = 0
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            vectors = await self.embed([c for _, c in batch], "document")
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO documents (source, content, embedding) VALUES (%s, %s, %s)",
                        [
                            (src, content, np.array(vec, dtype=np.float32))
                            for (src, content), vec in zip(batch, vectors, strict=True)
                        ],
                    )
            inserted += len(batch)
        return inserted
