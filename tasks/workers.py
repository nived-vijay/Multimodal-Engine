import hashlib
import json
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

import psycopg
from langchain_openai import OpenAIEmbeddings

from config import get_postgres_dsn, settings
from pipeline.chunking import HierarchicalChunkingEngine, ParentBlock
from storage.blob_store import blob_store

logger = logging.getLogger(__name__)

try:
    from tasks.celery_app import celery_app
except Exception:
    celery_app = None


def get_db_connection():
    return psycopg.connect(get_postgres_dsn())


def compute_file_hash(file_path: str) -> str:
    """Computes SHA-256 hash of a file for idempotent ingestion tracking."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def update_manifest_status(
    file_hash: str,
    file_uri: str,
    file_type: str,
    status: str,
    chunk_count: int = 0,
    error_log: Optional[str] = None,
):
    """Transactionally updates the ingestion_manifest table."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_manifest
                    (file_hash, file_uri, file_type, status, chunk_count, error_log, last_ingested_at)
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (file_hash) DO UPDATE SET
                    file_uri = EXCLUDED.file_uri,
                    status = EXCLUDED.status,
                    chunk_count = EXCLUDED.chunk_count,
                    error_log = EXCLUDED.error_log,
                    last_ingested_at = NOW();
                """,
                (file_hash, file_uri, file_type, status, chunk_count, error_log),
            )
        conn.commit()


def _parent_block_to_dict(block: ParentBlock) -> Dict[str, Any]:
    return {
        "id": block.id,
        "content": block.content,
        "file_hash": block.file_hash,
        "metadata": block.metadata,
        "children": [
            {
                "id": c.id,
                "parent_id": c.parent_id,
                "content": c.content,
                "bounding_box": c.bounding_box,
                "start_time": c.start_time,
                "end_time": c.end_time,
                "metadata": c.metadata,
            }
            for c in block.children
        ],
    }


def extract_document_blocks(file_path: str, file_hash: str) -> List[Dict[str, Any]]:
    """Extracts and hierarchically chunks a document into serializable parent/child dicts."""
    ext = os.path.splitext(file_path)[1].lower()
    chunk_engine = HierarchicalChunkingEngine()
    parent_blocks: List[Dict[str, Any]] = []

    if ext == ".pdf":
        try:
            from pipeline.vision_triage import DocumentVisionTriageEngine

            triage_engine = DocumentVisionTriageEngine()
            pages = triage_engine.triage_pdf(file_path, file_hash)
            for p in pages:
                p_blocks = chunk_engine.split_generic_text(
                    content=p.content,
                    file_hash=file_hash,
                    source=file_path,
                    bboxes=p.bounding_boxes,
                )
                for b in p_blocks:
                    b.metadata["page_number"] = p.page_number
                    b.metadata["is_visual_heavy"] = p.is_visual_heavy
                    if p.image_uri:
                        b.metadata["tile_uri"] = p.image_uri
                    parent_blocks.append(_parent_block_to_dict(b))
        except ImportError:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            for page_idx, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                p_blocks = chunk_engine.split_generic_text(
                    content=text, file_hash=file_hash, source=file_path
                )
                for b in p_blocks:
                    b.metadata["page_number"] = page_idx + 1
                    parent_blocks.append(_parent_block_to_dict(b))
    elif ext == ".md":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parent_blocks = [_parent_block_to_dict(b) for b in chunk_engine.split_markdown(content, file_hash, file_path)]
    elif ext == ".csv":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parent_blocks = [
            _parent_block_to_dict(b) for b in chunk_engine.split_tabular_csv(content, file_hash, file_path)
        ]
    elif ext in {".py", ".js", ".ts", ".html", ".css"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parent_blocks = [
            _parent_block_to_dict(b) for b in chunk_engine.split_code(content, ext, file_hash, file_path)
        ]
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parent_blocks = [
            _parent_block_to_dict(b) for b in chunk_engine.split_generic_text(content, file_hash, file_path)
        ]

    return parent_blocks


def index_embeddings_sync(
    file_hash: str,
    file_uri: str,
    file_type: str,
    parent_blocks: List[Dict[str, Any]],
) -> int:
    """Generates embeddings in batches and atomically writes parent/child chunks to pgvector."""
    embeddings_model = OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )

    all_children = [c for p in parent_blocks for c in p.get("children", [])]
    if not all_children:
        update_manifest_status(file_hash, file_uri, file_type, status="COMPLETED", chunk_count=0)
        return 0

    child_texts = [c["content"] for c in all_children]
    all_vectors: List[List[float]] = []
    batch_size = settings.embedding_batch_size
    for i in range(0, len(child_texts), batch_size):
        all_vectors.extend(embeddings_model.embed_documents(child_texts[i : i + batch_size]))

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM parent_documents WHERE file_hash = %s", (file_hash,))

            for p in parent_blocks:
                cur.execute(
                    """
                    INSERT INTO parent_documents (id, file_hash, content, metadata)
                    VALUES (%s, %s, %s, %s::jsonb)
                    """,
                    (p["id"], file_hash, p["content"], json.dumps(p.get("metadata", {}))),
                )

            for c, vector in zip(all_children, all_vectors):
                vec_str = "[" + ",".join(map(str, vector)) + "]"
                bbox_json = json.dumps(c.get("bounding_box")) if c.get("bounding_box") else None
                cur.execute(
                    """
                    INSERT INTO document_embeddings
                        (id, parent_id, file_hash, content, embedding, bounding_box, start_time, end_time, metadata)
                    VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb, %s, %s, %s::jsonb)
                    """,
                    (
                        c["id"],
                        c["parent_id"],
                        file_hash,
                        c["content"],
                        vec_str,
                        bbox_json,
                        c.get("start_time"),
                        c.get("end_time"),
                        json.dumps(c.get("metadata", {})),
                    ),
                )
        conn.commit()

    update_manifest_status(file_hash, file_uri, file_type, status="COMPLETED", chunk_count=len(all_children))
    logger.info("Indexed %d chunks for %s", len(all_children), os.path.basename(file_uri))
    return len(all_children)


def ingest_file_sync(file_path: str, file_hash: Optional[str] = None) -> int:
    """Synchronous ingestion path used by CLI scripts and non-Celery thread fallback."""
    file_hash = file_hash or compute_file_hash(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    file_type = "pdf" if ext == ".pdf" else ext.lstrip(".") or "txt"
    update_manifest_status(file_hash, file_path, file_type, status="PROCESSING")

    try:
        blob_store.upload_file(file_path, f"raw_documents/{file_hash}{ext}")
        parent_blocks = extract_document_blocks(file_path, file_hash)
        return index_embeddings_sync(file_hash, file_path, file_type, parent_blocks)
    except Exception as exc:
        logger.error("Failed ingesting %s: %s", os.path.basename(file_path), exc)
        update_manifest_status(file_hash, file_path, file_type, status="FAILED", error_log=str(exc))
        raise


if celery_app is not None:

    @celery_app.task(name="tasks.workers.ingest_document_task", bind=True, max_retries=3)
    def ingest_document_task(self, file_path: str, file_hash: Optional[str] = None):
        """Asynchronous document ingestion worker."""
        try:
            file_hash = file_hash or compute_file_hash(file_path)
            ext = os.path.splitext(file_path)[1].lower()
            file_type = "pdf" if ext == ".pdf" else ext.lstrip(".") or "txt"

            update_manifest_status(file_hash, file_path, file_type, status="PROCESSING")
            blob_store.upload_file(file_path, f"raw_documents/{file_hash}{ext}")
            parent_blocks = extract_document_blocks(file_path, file_hash)
            index_embeddings_task.delay(file_hash, file_path, file_type, parent_blocks)
        except Exception as exc:
            if file_hash:
                update_manifest_status(file_hash, file_path, "document", status="FAILED", error_log=str(exc))
            raise self.retry(exc=exc, countdown=10)

    @celery_app.task(name="tasks.workers.ingest_media_task", bind=True, max_retries=3)
    def ingest_media_task(self, file_path: str, file_hash: Optional[str] = None):
        """Asynchronous audio/video ingestion worker."""
        try:
            from pipeline.media_processor import ContinuousMediaProcessor

            file_hash = file_hash or compute_file_hash(file_path)
            ext = os.path.splitext(file_path)[1].lower()
            file_type = "video" if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"} else "audio"

            update_manifest_status(file_hash, file_path, file_type, status="PROCESSING")
            blob_store.upload_file(file_path, f"raw_media/{file_hash}{ext}")

            processor = ContinuousMediaProcessor()
            media_chunks = processor.process_media(file_path, file_hash)

            parent_blocks: List[Dict[str, Any]] = []
            for m_chunk in media_chunks:
                p_id = str(uuid.uuid4())
                c_id = str(uuid.uuid4())
                parent_blocks.append(
                    {
                        "id": p_id,
                        "content": m_chunk.content,
                        "file_hash": file_hash,
                        "metadata": {
                            "source": file_path,
                            "media_type": m_chunk.media_type,
                            "start_time": m_chunk.start_time,
                            "end_time": m_chunk.end_time,
                            "tile_uri": m_chunk.tile_uri,
                        },
                        "children": [
                            {
                                "id": c_id,
                                "parent_id": p_id,
                                "content": m_chunk.content,
                                "bounding_box": m_chunk.bounding_box,
                                "start_time": m_chunk.start_time,
                                "end_time": m_chunk.end_time,
                                "metadata": {
                                    "source": file_path,
                                    "media_type": m_chunk.media_type,
                                    "tile_uri": m_chunk.tile_uri,
                                },
                            }
                        ],
                    }
                )

            index_embeddings_task.delay(file_hash, file_path, file_type, parent_blocks)
        except Exception as exc:
            if file_hash:
                update_manifest_status(file_hash, file_path, "media", status="FAILED", error_log=str(exc))
            raise self.retry(exc=exc, countdown=15)

    @celery_app.task(name="tasks.workers.index_embeddings_task", bind=True)
    def index_embeddings_task(self, file_hash: str, file_uri: str, file_type: str, parent_blocks: List[Dict[str, Any]]):
        """Asynchronous batch embedding & pgvector indexing worker."""
        try:
            index_embeddings_sync(file_hash, file_uri, file_type, parent_blocks)
        except Exception as exc:
            update_manifest_status(file_hash, file_uri, file_type, status="FAILED", error_log=str(exc))
            raise
