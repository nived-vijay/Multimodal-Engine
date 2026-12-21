import json
import logging
import os
from typing import Generator, Optional

from flask import Blueprint, Response, jsonify, request, stream_with_context
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import settings
from prompts import build_system_prompt
from retrieval.hybrid_search import HybridRerankRetrievalEngine

logger = logging.getLogger(__name__)

chat_bp = Blueprint("chat_stream", __name__)
_retrieval_engine: Optional[HybridRerankRetrievalEngine] = None


def get_retrieval_engine() -> HybridRerankRetrievalEngine:
    """Lazily initializes the retrieval engine so imports succeed without credentials."""
    global _retrieval_engine
    if _retrieval_engine is None:
        _retrieval_engine = HybridRerankRetrievalEngine()
    return _retrieval_engine


def _build_llm(
    byok_key: Optional[str] = None,
    byok_provider: Optional[str] = None,
    byok_model: Optional[str] = None,
):
    """Instantiates the configured LLM client. BYOK values live only in request memory."""
    provider = (byok_provider or settings.llm_provider).lower()
    model = byok_model or settings.llm_model

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": model if model != "llama-3.3-70b-versatile" else "gpt-4o-mini",
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        }
        if byok_key:
            kwargs["api_key"] = byok_key
        return ChatOpenAI(**kwargs)

    from langchain_groq import ChatGroq

    kwargs = {
        "model": model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }
    if byok_key:
        kwargs["api_key"] = byok_key
    return ChatGroq(**kwargs)


def format_citations(retrieved_chunks):
    """Formats structured citation objects for SSE events and prompt grounding."""
    citations = []
    formatted_context_list = []

    for chunk in retrieved_chunks:
        source_name = os.path.basename(chunk.file_uri)
        page = chunk.metadata.get("page_number", 1)

        citation = {
            "id": chunk.chunk_id,
            "source": source_name,
            "bounding_box": chunk.bounding_box,
            "start_time": chunk.start_time,
            "end_time": chunk.end_time,
            "media_type": chunk.metadata.get("media_type", "document"),
            "rrf_score": round(chunk.rrf_score, 4),
            "rerank_score": round(chunk.rerank_score, 4),
        }

        if chunk.start_time is not None and chunk.end_time is not None:
            citation["deep_link"] = f"?t={int(chunk.start_time)},{int(chunk.end_time)}"
        elif page:
            citation["page_number"] = page

        citations.append(citation)

        if chunk.start_time is not None:
            ctx_str = (
                f"--- MEDIA: {source_name} | TIME: {chunk.start_time:.1f}s - {chunk.end_time:.1f}s ---\n"
                f"{chunk.parent_content}\n"
            )
        else:
            ctx_str = f"--- DOCUMENT: {source_name} | PAGE: {page} ---\n{chunk.parent_content}\n"
        formatted_context_list.append(ctx_str)

    return citations, "\n".join(formatted_context_list)


@chat_bp.route("/api/chat/stream", methods=["POST"])
def sse_chat_stream():
    """
    Typed Server-Sent Events (SSE) streaming endpoint.
    Emits:
      - event: citation -> structured JSON citation metadata
      - event: text     -> LLM token stream (JSON-encoded string)
      - event: done     -> final completion payload
      - event: error    -> structured error payload
    Supports optional per-request BYOK headers (never stored or logged):
      - X-BYOK-API-Key, X-BYOK-Provider, X-BYOK-Model
    """
    data = request.json or {}
    user_message = data.get("message", "").strip()
    history = data.get("history", [])
    metadata_filter = data.get("filter") if isinstance(data.get("filter"), dict) else None

    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    byok_key = request.headers.get("X-BYOK-API-Key", "").strip() or None
    byok_provider = request.headers.get("X-BYOK-Provider", "").strip() or None
    byok_model = request.headers.get("X-BYOK-Model", "").strip() or None

    def generate_events() -> Generator[str, None, None]:
        try:
            engine = get_retrieval_engine()
            retrieved_chunks = engine.search(
                user_message,
                top_k=settings.retrieval_top_k,
                metadata_filter=metadata_filter,
            )
            citations, formatted_context = format_citations(retrieved_chunks)

            yield f"event: citation\ndata: {json.dumps(citations)}\n\n"

            llm = _build_llm(byok_key=byok_key, byok_provider=byok_provider, byok_model=byok_model)
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", build_system_prompt(formatted_context)),
                    MessagesPlaceholder("conversation_history"),
                    ("human", "{user_input}"),
                ]
            )
            chain = prompt | llm | StrOutputParser()

            formatted_history = []
            for item in history:
                role = "assistant" if item.get("role") in {"ai", "assistant"} else "user"
                formatted_history.append((role, item.get("content", "")))

            for token in chain.stream(
                {"conversation_history": formatted_history, "user_input": user_message}
            ):
                yield f"event: text\ndata: {json.dumps(token)}\n\n"

            yield f"event: done\ndata: {json.dumps({'status': 'complete'})}\n\n"
        except Exception as exc:
            logger.error("Error in sse_chat_stream: %s", type(exc).__name__)
            yield f"event: error\ndata: {json.dumps({'error': 'Failed to process chat request.'})}\n\n"

    return Response(
        stream_with_context(generate_events()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@chat_bp.route("/api/chat", methods=["POST"])
def standard_chat():
    """Plain-text streaming endpoint for lightweight clients."""
    data = request.json or {}
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    byok_key = request.headers.get("X-BYOK-API-Key", "").strip() or None
    byok_provider = request.headers.get("X-BYOK-Provider", "").strip() or None
    byok_model = request.headers.get("X-BYOK-Model", "").strip() or None

    def generate():
        try:
            engine = get_retrieval_engine()
            retrieved_chunks = engine.search(user_message, top_k=settings.retrieval_top_k)
            _, formatted_context = format_citations(retrieved_chunks)

            llm = _build_llm(byok_key=byok_key, byok_provider=byok_provider, byok_model=byok_model)
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", build_system_prompt(formatted_context)),
                    ("human", "{user_input}"),
                ]
            )
            chain = prompt | llm | StrOutputParser()
            for chunk in chain.stream({"user_input": user_message}):
                yield chunk
        except Exception as exc:
            logger.error("Error in standard_chat: %s", type(exc).__name__)
            yield "\n[Error: Failed to process chat request.]"

    return Response(stream_with_context(generate()), mimetype="text/plain")
