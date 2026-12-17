CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id         bigserial PRIMARY KEY,
    source     text NOT NULL,
    content    text NOT NULL,
    embedding  vector(1024) NOT NULL,   -- must match the embedding model's dimension
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedding vector_cosine_ops);
