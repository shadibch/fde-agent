"""Load .md / .txt files from a folder into pgvector.

uv run python -m scripts.ingest ./kb
"""

import asyncio
import sys
from pathlib import Path

import httpx
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings
from app.rag import Retriever, chunk_text


def load_docs(folder: str) -> list[tuple[str, str]]:
    """Blocking file I/O stays OUT of the event loop."""
    docs: list[tuple[str, str]] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            for chunk in chunk_text(path.read_text(encoding="utf-8")):
                docs.append((path.name, chunk))
    return docs


async def main(docs: list[tuple[str, str]]) -> None:
    s = get_settings()

    async def configure(conn):  # type: ignore[no-untyped-def]
        await register_vector_async(conn)

    async with (
        httpx.AsyncClient(timeout=60) as http,
        AsyncConnectionPool(s.database_url, open=False, configure=configure) as pool,
    ):
        n = await Retriever(pool, http, s).add_documents(docs)
    print(f"inserted {n} chunks")


if __name__ == "__main__":
    settings = get_settings()
    if not settings.database_url or not settings.voyage_api_key:
        sys.exit("Set DATABASE_URL and VOYAGE_API_KEY first")
    folder = sys.argv[1] if len(sys.argv) > 1 else "./kb"
    chunks = load_docs(folder)
    print(f"{len(chunks)} chunks from {folder}")
    asyncio.run(main(chunks))
