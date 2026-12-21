"""
Centralized configuration for the Multimodal Hybrid RAG Engine.

All tunable RAG parameters, model selections, storage settings, and service
endpoints are driven by environment variables (see .env.example).
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class AppSettings:
    # Branding & Identity (override via .env)
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Multimodal RAG Engine"))
    company_name: str = field(default_factory=lambda: os.getenv("COMPANY_NAME", "YOUR_COMPANY"))
    company_website_url: str = field(default_factory=lambda: os.getenv("COMPANY_WEBSITE_URL", "https://example.com"))
    collection_name: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "knowledge_base"))

    # Server & Auth
    secret_key: str = field(default_factory=lambda: os.getenv("SECRET_KEY", ""))
    flask_debug: bool = field(default_factory=lambda: _get_bool("FLASK_DEBUG", False))
    port: int = field(default_factory=lambda: _get_int("PORT", 5000))
    admin_username: str = field(default_factory=lambda: os.getenv("ADMIN_USERNAME", ""))
    admin_password: str = field(default_factory=lambda: os.getenv("ADMIN_PASSWORD", ""))
    user_username: str = field(default_factory=lambda: os.getenv("USER_USERNAME", ""))
    user_password: str = field(default_factory=lambda: os.getenv("USER_PASSWORD", ""))
    allow_guest_demo: bool = field(default_factory=lambda: _get_bool("ALLOW_GUEST_DEMO", False))
    cors_allowed_origins: str = field(default_factory=lambda: os.getenv("CORS_ALLOWED_ORIGINS", ""))

    # Database (PostgreSQL + pgvector)
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))

    # Chunking Parameters
    parent_chunk_size: int = field(default_factory=lambda: _get_int("PARENT_CHUNK_SIZE", 4000))
    parent_chunk_overlap: int = field(default_factory=lambda: _get_int("PARENT_CHUNK_OVERLAP", 400))
    child_chunk_size: int = field(default_factory=lambda: _get_int("CHILD_CHUNK_SIZE", 800))
    child_chunk_overlap: int = field(default_factory=lambda: _get_int("CHILD_CHUNK_OVERLAP", 120))
    tabular_parent_rows: int = field(default_factory=lambda: _get_int("TABULAR_PARENT_ROWS", 25))
    tabular_child_rows: int = field(default_factory=lambda: _get_int("TABULAR_CHILD_ROWS", 5))

    # Embedding Configuration
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "openai").lower())
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_dimensions: int = field(default_factory=lambda: _get_int("EMBEDDING_DIMENSIONS", 1536))
    embedding_batch_size: int = field(default_factory=lambda: _get_int("EMBEDDING_BATCH_SIZE", 100))

    # Hybrid Retrieval & Reranking
    retrieval_rrf_k: int = field(default_factory=lambda: _get_int("RETRIEVAL_RRF_K", 60))
    retrieval_top_candidates: int = field(default_factory=lambda: _get_int("RETRIEVAL_TOP_CANDIDATES", 50))
    retrieval_top_k: int = field(default_factory=lambda: _get_int("RETRIEVAL_TOP_K", 5))
    reranker_enabled: bool = field(default_factory=lambda: _get_bool("RERANKER_ENABLED", True))
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    reranker_max_candidates: int = field(default_factory=lambda: _get_int("RERANKER_MAX_CANDIDATES", 25))
    reranker_max_length: int = field(default_factory=lambda: _get_int("RERANKER_MAX_LENGTH", 512))
    reranker_threshold: float = field(default_factory=lambda: _get_float("RERANKER_THRESHOLD", -10.0))

    # LLM Generation
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.2))
    llm_max_tokens: int = field(default_factory=lambda: _get_int("LLM_MAX_TOKENS", 1024))

    # Multimodal Processing (Optional Heavy Workers)
    vision_model: str = field(default_factory=lambda: os.getenv("VISION_MODEL", "gpt-4o-mini"))
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "whisper-1"))
    pdf_triage_high_dpi: int = field(default_factory=lambda: _get_int("PDF_TRIAGE_HIGH_DPI", 200))
    pdf_triage_min_text_chars: int = field(default_factory=lambda: _get_int("PDF_TRIAGE_MIN_TEXT_CHARS", 250))
    pdf_triage_max_images: int = field(default_factory=lambda: _get_int("PDF_TRIAGE_MAX_IMAGES", 1))
    pdf_triage_max_drawings: int = field(default_factory=lambda: _get_int("PDF_TRIAGE_MAX_DRAWINGS", 15))
    media_scene_threshold: float = field(default_factory=lambda: _get_float("MEDIA_SCENE_THRESHOLD", 30.0))
    media_min_scene_interval: float = field(default_factory=lambda: _get_float("MEDIA_MIN_SCENE_INTERVAL", 4.0))

    # Async Queue & Object Storage (Optional)
    celery_broker_url: str = field(default_factory=lambda: os.getenv("CELERY_BROKER_URL", ""))
    celery_result_backend: str = field(default_factory=lambda: os.getenv("CELERY_RESULT_BACKEND", ""))
    s3_endpoint_url: str = field(default_factory=lambda: os.getenv("S3_ENDPOINT_URL", ""))
    s3_access_key: str = field(default_factory=lambda: os.getenv("S3_ACCESS_KEY", ""))
    s3_secret_key: str = field(default_factory=lambda: os.getenv("S3_SECRET_KEY", ""))
    s3_bucket_name: str = field(default_factory=lambda: os.getenv("S3_BUCKET_NAME", "rag-multimodal-storage"))
    s3_region: str = field(default_factory=lambda: os.getenv("S3_REGION", "us-east-1"))

    # File Upload Constraints
    upload_dir: str = field(
        default_factory=lambda: os.getenv(
            "UPLOAD_DIR",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads"),
        )
    )
    max_upload_mb: int = field(default_factory=lambda: _get_int("MAX_UPLOAD_MB", 50))


settings = AppSettings()


def get_postgres_dsn() -> str:
    """Returns a psycopg-compatible PostgreSQL DSN from DATABASE_URL."""
    dsn = settings.database_url or os.getenv("DATABASE_URL", "")
    if not dsn:
        raise ValueError("DATABASE_URL environment variable is required. See .env.example.")
    if dsn.startswith("postgresql+psycopg://"):
        return dsn.replace("postgresql+psycopg://", "postgresql://", 1)
    return dsn
