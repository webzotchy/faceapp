CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE persons (
    id SERIAL PRIMARY KEY,
    full_name TEXT NOT NULL,
    slug TEXT UNIQUE NOT NULL DEFAULT gen_random_uuid()::text,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE face_embeddings (
    person_id INTEGER REFERENCES persons(id) ON DELETE CASCADE,
    embedding vector(128) NOT NULL
);

CREATE INDEX ON face_embeddings USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
