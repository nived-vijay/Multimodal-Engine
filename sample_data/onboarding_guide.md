# Team Onboarding Guide

## Getting Started Checklist

New contributors deploying the sample workspace should complete the following steps:

1. Copy `.env.example` to `.env` and fill in your PostgreSQL settings and LLM API key.
2. Start PostgreSQL with `pgvector` using `docker compose up -d`. The database initializes `db/init.sql` automatically on first launch.
3. Run `python scripts/ingest_samples.py` to chunk, embed, and index the bundled sample documents.
4. Start the web server with `python app.py` and open the configured local port in a browser.

## Configuration Guidelines

All runtime parameters live in `config.py` and are controlled through environment variables:

- **Chunk sizing:** Increase `PARENT_CHUNK_SIZE` for long policy or engineering docs; reduce `CHILD_CHUNK_SIZE` for dense FAQ entries.
- **Model providers:** Set `LLM_PROVIDER=groq` for low-latency inference or `LLM_PROVIDER=openai` for OpenAI chat models.
- **Reranking:** Set `RERANKER_ENABLED=false` on memory-constrained environments where loading a local Cross-Encoder model is impractical.

## Security Defaults

- Never commit `.env` files, API keys, or uploaded source documents to version control.
- Rotate `SECRET_KEY` and admin credentials before exposing any instance outside localhost.
- Keep `ALLOW_GUEST_DEMO=false` in shared or production environments.
- When accepting Bring Your Own Key (BYOK) requests from a separate frontend, transmit keys strictly via request headers (`X-BYOK-API-Key`) over HTTPS and never persist or log them.
