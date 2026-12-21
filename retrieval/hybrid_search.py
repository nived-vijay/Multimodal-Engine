import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import psycopg
from langchain_openai import OpenAIEmbeddings

from config import get_postgres_dsn, settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    parent_id: str
    content: str
    parent_content: str
    file_hash: str
    file_uri: str
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    bounding_box: Optional[List[float]] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridRerankRetrievalEngine:
    """
    Two-Stage Hybrid Dense + Sparse RRF Retrieval & Optional Cross-Encoder Reranker.
    - Dense Search: pgvector HNSW cosine similarity
    - Sparse Search: PostgreSQL Full-Text Search on tsvector via GIN index
    - Metadata Filtering: optional JSONB containment (@>) backed by GIN index
    - Fusion: Reciprocal Rank Fusion (RRF)
    - Reranking: Cross-Encoder model scoring down to top_k parent contexts
    """

    def __init__(
        self,
        rrf_k: Optional[int] = None,
        top_candidates: Optional[int] = None,
        final_top_k: Optional[int] = None,
        reranker_enabled: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        reranker_max_candidates: Optional[int] = None,
        reranker_threshold: Optional[float] = None,
    ):
        self.rrf_k = rrf_k if rrf_k is not None else settings.retrieval_rrf_k
        self.top_candidates = (
            top_candidates if top_candidates is not None else settings.retrieval_top_candidates
        )
        self.final_top_k = final_top_k if final_top_k is not None else settings.retrieval_top_k
        self.reranker_enabled = (
            reranker_enabled if reranker_enabled is not None else settings.reranker_enabled
        )
        self.reranker_model = reranker_model or settings.reranker_model
        self.reranker_max_candidates = (
            reranker_max_candidates
            if reranker_max_candidates is not None
            else settings.reranker_max_candidates
        )
        self.reranker_threshold = (
            reranker_threshold if reranker_threshold is not None else settings.reranker_threshold
        )

        self.embeddings_model = OpenAIEmbeddings(
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
        )
        self.reranker = None
        if self.reranker_enabled:
            self._init_reranker()

    def _init_reranker(self):
        try:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(self.reranker_model, max_length=settings.reranker_max_length)
            logger.info("Initialized CrossEncoder reranker (%s).", self.reranker_model)
        except Exception as exc:
            logger.warning("CrossEncoder unavailable (%s). Using RRF ranking only.", exc)
            self.reranker = None

    def _get_db_connection(self):
        return psycopg.connect(get_postgres_dsn())

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        """
        Executes hybrid retrieval:
        1. Dense HNSW query -> top_candidates
        2. Sparse GIN FTS query -> top_candidates
        3. Reciprocal Rank Fusion (RRF)
        4. Optional Cross-Encoder reranking + threshold filter -> top_k
        """
        limit_k = top_k if top_k is not None else self.final_top_k
        query_vector = self.embeddings_model.embed_query(query)
        vec_str = "[" + ",".join(map(str, query_vector)) + "]"

        filter_json = json.dumps(metadata_filter) if metadata_filter else None
        dense_results: List[Dict[str, Any]] = []
        sparse_results: List[Dict[str, Any]] = []

        with self._get_db_connection() as conn:
            with conn.cursor() as cur:
                # 1. Dense Search via HNSW Index (Cosine Distance <=>)
                dense_sql = """
                    SELECT
                        de.id, de.parent_id, de.file_hash, de.content,
                        de.bounding_box, de.start_time, de.end_time, de.metadata,
                        pd.content AS parent_content, im.file_uri,
                        (de.embedding <=> %s::vector) AS distance
                    FROM document_embeddings de
                    JOIN parent_documents pd ON de.parent_id = pd.id
                    JOIN ingestion_manifest im ON de.file_hash = im.file_hash
                """
                dense_params: List[Any] = [vec_str]
                if filter_json:
                    dense_sql += " WHERE de.metadata @> %s::jsonb"
                    dense_params.append(filter_json)
                dense_sql += " ORDER BY distance ASC LIMIT %s;"
                dense_params.append(self.top_candidates)

                cur.execute(dense_sql, dense_params)
                for row in cur.fetchall():
                    dense_results.append(self._row_to_dict(row))

                # 2. Sparse Search via GIN Full-Text Index
                sparse_sql = """
                    SELECT
                        de.id, de.parent_id, de.file_hash, de.content,
                        de.bounding_box, de.start_time, de.end_time, de.metadata,
                        pd.content AS parent_content, im.file_uri,
                        ts_rank_cd(de.content_tsv, plainto_tsquery('english', %s)) AS rank_score
                    FROM document_embeddings de
                    JOIN parent_documents pd ON de.parent_id = pd.id
                    JOIN ingestion_manifest im ON de.file_hash = im.file_hash
                    WHERE de.content_tsv @@ plainto_tsquery('english', %s)
                """
                sparse_params: List[Any] = [query, query]
                if filter_json:
                    sparse_sql += " AND de.metadata @> %s::jsonb"
                    sparse_params.append(filter_json)
                sparse_sql += " ORDER BY rank_score DESC LIMIT %s;"
                sparse_params.append(self.top_candidates)

                cur.execute(sparse_sql, sparse_params)
                for row in cur.fetchall():
                    sparse_results.append(self._row_to_dict(row))

        # 3. Reciprocal Rank Fusion (RRF)
        candidates_map: Dict[str, RetrievedChunk] = {}

        for rank, res in enumerate(dense_results):
            cid = res["id"]
            rrf_contrib = 1.0 / (self.rrf_k + (rank + 1))
            candidates_map[cid] = RetrievedChunk(
                chunk_id=cid,
                parent_id=res["parent_id"],
                content=res["content"],
                parent_content=res["parent_content"],
                file_hash=res["file_hash"],
                file_uri=res["file_uri"],
                dense_rank=rank + 1,
                rrf_score=rrf_contrib,
                bounding_box=res["bounding_box"],
                start_time=res["start_time"],
                end_time=res["end_time"],
                metadata=res["metadata"],
            )

        for rank, res in enumerate(sparse_results):
            cid = res["id"]
            rrf_contrib = 1.0 / (self.rrf_k + (rank + 1))
            if cid in candidates_map:
                candidates_map[cid].sparse_rank = rank + 1
                candidates_map[cid].rrf_score += rrf_contrib
            else:
                candidates_map[cid] = RetrievedChunk(
                    chunk_id=cid,
                    parent_id=res["parent_id"],
                    content=res["content"],
                    parent_content=res["parent_content"],
                    file_hash=res["file_hash"],
                    file_uri=res["file_uri"],
                    sparse_rank=rank + 1,
                    rrf_score=rrf_contrib,
                    bounding_box=res["bounding_box"],
                    start_time=res["start_time"],
                    end_time=res["end_time"],
                    metadata=res["metadata"],
                )

        ranked_candidates = sorted(candidates_map.values(), key=lambda x: x.rrf_score, reverse=True)
        rerank_pool = ranked_candidates[: self.reranker_max_candidates]

        # 4. Optional Cross-Encoder Reranker + threshold filtering
        if self.reranker and rerank_pool:
            pairs = [[query, c.content] for c in rerank_pool]
            scores = self.reranker.predict(pairs)
            for chunk, score in zip(rerank_pool, scores):
                chunk.rerank_score = float(score)
            filtered = [c for c in rerank_pool if c.rerank_score >= self.reranker_threshold]
            if not filtered:
                filtered = rerank_pool
            return sorted(filtered, key=lambda x: x.rerank_score, reverse=True)[:limit_k]

        return ranked_candidates[:limit_k]

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        return {
            "id": str(row[0]),
            "parent_id": str(row[1]),
            "file_hash": row[2],
            "content": row[3],
            "bounding_box": row[4],
            "start_time": float(row[5]) if row[5] is not None else None,
            "end_time": float(row[6]) if row[6] is not None else None,
            "metadata": row[7] if isinstance(row[7], dict) else json.loads(row[7] or "{}"),
            "parent_content": row[8],
            "file_uri": row[9],
            "score": float(row[10]),
        }
