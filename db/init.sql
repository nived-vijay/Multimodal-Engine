-- Production Database Schema for Multimodal Hybrid RAG
-- Enables pgvector extension, ingestion manifest tracking, parent-child chunk mapping,
-- HNSW vector indexing, full-text search GIN indexing, and JSONB/GIN metadata indexing.
-- Schema only: contains no application data rows.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1. Ingestion Manifest Table: Idempotency & Deduplication
CREATE TABLE IF NOT EXISTS ingestion_manifest (
    file_hash VARCHAR(64) PRIMARY KEY,
    file_uri TEXT NOT NULL,
    file_type VARCHAR(32) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING', -- PENDING, PROCESSING, COMPLETED, FAILED
    chunk_count INT NOT NULL DEFAULT 0,
    error_log TEXT,
    last_ingested_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_manifest_status ON ingestion_manifest(status);

-- 2. Parent Documents Table: Contextual block storage (1,000 - 2,000 tokens)
CREATE TABLE IF NOT EXISTS parent_documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    file_hash VARCHAR(64) NOT NULL REFERENCES ingestion_manifest(file_hash) ON DELETE CASCADE,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_parent_docs_hash ON parent_documents(file_hash);
CREATE INDEX IF NOT EXISTS idx_parent_docs_metadata_gin ON parent_documents USING gin(metadata jsonb_path_ops);

-- 3. Document Embeddings Table: Leaf Chunks (150 - 300 tokens) + Spatial & Temporal Indexing
-- Adjust vector(1536) if EMBEDDING_DIMENSIONS differs for your embedding model.
CREATE TABLE IF NOT EXISTS document_embeddings (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    parent_id UUID NOT NULL REFERENCES parent_documents(id) ON DELETE CASCADE,
    file_hash VARCHAR(64) NOT NULL REFERENCES ingestion_manifest(file_hash) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    bounding_box JSONB, -- [ymin, xmin, ymax, xmax] normalized coordinates
    start_time NUMERIC(10, 3), -- Second precision with ms resolution for media deep-linking
    end_time NUMERIC(10, 3),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Fast Cascade & Filter Indexes
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_parent ON document_embeddings(parent_id);
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_hash ON document_embeddings(file_hash);

-- JSONB Metadata GIN Index (Fast attribute filtering on source, media_type, page_number, etc.)
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_metadata_gin ON document_embeddings USING gin(metadata jsonb_path_ops);

-- Full-Text Search GIN Index (Sparse Retrieval)
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_tsv ON document_embeddings USING gin(content_tsv);

-- HNSW Vector Index (Dense Retrieval with logarithmic search complexity)
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_hnsw
ON document_embeddings
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
