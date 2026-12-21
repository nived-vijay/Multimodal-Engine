# Platform Architecture Overview

## Core Retrieval Design

The knowledge assistant uses a two-stage hybrid retrieval pipeline backed by PostgreSQL and the `pgvector` extension. Instead of relying on dense vector similarity alone, every query runs in parallel against two complementary indexes:

1. **Dense Vector Search (HNSW):** Compares the query embedding against leaf chunk embeddings using cosine distance (`<=>`). The HNSW index provides logarithmic lookup latency at scale.
2. **Sparse Lexical Search (GIN):** Evaluates PostgreSQL full-text search (`ts_rank_cd` and `plainto_tsquery`) against a generated `tsvector` column indexed with GIN. This catches exact acronyms, SKU codes, and identifiers that embeddings can miss.

## Reciprocal Rank Fusion and Reranking

Results from both retrieval passes are merged with Reciprocal Rank Fusion (RRF), using a configurable smoothing constant `RETRIEVAL_RRF_K` (default `60`). The highest-ranked candidates can then pass through an optional Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to score query-passage pairs directly before returning the top-k parent context blocks to the LLM.

## Parent-Child Chunking Model

Documents are split into two linked layers:

- **Parent blocks** (default 4,000 characters with 400-character overlap) preserve surrounding context for the language model.
- **Child leaf chunks** (default 800 characters with 120-character overlap) are embedded and indexed so similarity searches stay sharp and focused.

Each chunk references an idempotent SHA-256 `file_hash` in the `ingestion_manifest` table. Re-ingesting a modified or duplicate file replaces old entries atomically inside a single database transaction.

## Streaming Responses

The API exposes `/api/chat/stream`, which streams Server-Sent Events (SSE) in three event types:

- `citation`: Structured source metadata (filename, page number or media timestamps, RRF score, and rerank score).
- `text`: Incremental JSON-encoded tokens emitted by the configured LLM provider.
- `done`: Completion signal once the response finishes streaming.
