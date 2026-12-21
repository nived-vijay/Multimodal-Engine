# Multimodal Hybrid RAG Engine

A self-hostable, open-source Retrieval-Augmented Generation (RAG) template built on **PostgreSQL + `pgvector`**, **hybrid dense/sparse Reciprocal Rank Fusion (RRF)**, **optional Cross-Encoder reranking**, **parent-child hierarchical chunking**, and **typed Server-Sent Events (SSE) streaming**.

> **Live Demo:** `[LIVE_VERCEL_DEMO_URL]` *(replace after deploying `vercel-demo/`)*

## Architecture Overview

```
Upload / Sample Data
        │
        ▼
  Ingestion Manifest (SHA-256 idempotency)
        │
        ├── Hierarchical Chunking (Markdown, CSV, Code, PDF, Text)
        ├── Optional PDF Vision Triage (PyMuPDF + Vision LLM)
        └── Optional Media Processing (Scene Keyframes + Whisper)
        │
        ▼
  PostgreSQL + pgvector
   ├── parent_documents      (expanded context blocks + JSONB GIN)
   └── document_embeddings   (child leaf vectors [HNSW] + tsvector [GIN] + JSONB [GIN])
        │
        ▼
  Two-Stage Hybrid Retrieval
   ├── Dense Cosine Search (pgvector HNSW)
   ├── Sparse Lexical Search (PostgreSQL FTS GIN)
   ├── Reciprocal Rank Fusion (configurable RRF k)
   └── Optional Cross-Encoder Reranker + Score Threshold
        │
        ▼
  SSE Streaming Endpoint (/api/chat/stream)
   ├── event: citation  (source metadata, page/time, RRF & rerank scores)
   ├── event: text      (streamed LLM tokens — Groq or OpenAI)
   └── event: done      (completion marker)
```

## Prerequisites

- Docker & Docker Compose (for PostgreSQL + `pgvector`)
- Python 3.10+
- An API key for embeddings (`OPENAI_API_KEY`) and generation (`GROQ_API_KEY` or `OPENAI_API_KEY`)
- *(Optional)* FFmpeg on `PATH` if ingesting audio/video files

## 5-Minute Quickstart

1. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Fill in `DATABASE_URL`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `SECRET_KEY`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `OPENAI_API_KEY`, and `GROQ_API_KEY` (if using `LLM_PROVIDER=groq`).

2. **Start PostgreSQL with `pgvector` (auto-applies `db/init.sql`):**
   ```bash
   docker compose up -d
   ```

3. **Install dependencies and ingest the synthetic sample corpus:**
   ```bash
   pip install -r requirements.txt
   python scripts/ingest_samples.py
   ```

4. **Run the server:**
   ```bash
   python app.py
   ```
   Open `http://localhost:5000/` in your browser.

### Optional Profiles

- **Background Workers (Celery + Redis):**
  ```bash
  docker compose --profile workers up -d
  celery -A tasks.celery_app worker -Q queue_documents,queue_media,queue_indexing --loglevel=info
  ```
- **Object Storage (MinIO / S3-compatible):**
  ```bash
  docker compose --profile storage up -d
  ```
  Set `S3_ENDPOINT_URL`, `S3_ACCESS_KEY`, and `S3_SECRET_KEY` in `.env`. When unset, files are stored cleanly under `./storage_data/`.

## Configuration Reference

Every tunable RAG parameter is centralized in `config.py` and controlled via `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | `4000` / `400` | Parent context block size |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | `800` / `120` | Embedded leaf chunk size |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `text-embedding-3-small` / `1536` | Vector embedding model |
| `RETRIEVAL_RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RETRIEVAL_TOP_CANDIDATES` / `RETRIEVAL_TOP_K` | `50` / `5` | Candidate pool and final context count |
| `RERANKER_ENABLED` / `RERANKER_MODEL` | `true` / `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local Cross-Encoder reranking |
| `RERANKER_THRESHOLD` | `-10.0` | Minimum rerank score threshold |
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `llama-3.3-70b-versatile` | Streaming generation provider & model |
| `CORS_ALLOWED_ORIGINS` | *(empty)* | Allowed origins for an external Vercel demo |

## API Endpoints

- `GET /api/health` — Liveness probe
- `POST /api/chat/stream` — Typed SSE stream (`citation`, `text`, `done`, `error`). Supports optional `filter` (JSONB metadata containment) and per-request BYOK headers (`X-BYOK-API-Key`, `X-BYOK-Provider`, `X-BYOK-Model`), which are never logged or stored.
- `POST /api/chat` — Plain-text streaming endpoint
- `GET /api/manifest` — Ingestion status and chunk counts (authenticated)
- `POST /upload` / `POST /delete/<filename>` — Admin document management

## Heavy Dependencies & Serverless Note

Dependencies such as `sentence-transformers`, `pymupdf`, `moviepy`, `celery`, `redis`, and `numpy` are designed for containerized or VM hosts — not serverless functions. For a Vercel frontend showcase, deploy `vercel-demo/` and point its `API_BASE_URL` env var to this container backend.

## License

MIT — see [LICENSE](./LICENSE).
