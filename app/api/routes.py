"""
FastAPI route handlers for the RAG Playground.

Endpoints
---------
GET  /health                    – liveness check
GET  /api/models                – list embedding models
GET  /api/strategies            – list chunking strategies + descriptions
POST /api/upload                – upload document, returns session_id + parsed text
POST /api/chunk                 – chunk text, embed, index, return chunks + metrics
POST /api/search                – similarity / hybrid search within a session
POST /api/compare               – compare all strategies side-by-side on the same text
DELETE /api/session/{id}        – clean up a session
"""

from __future__ import annotations

import traceback
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
from loguru import logger

from app.api.schemas import (
    ChunkRequest,
    ChunkResponse,
    ChunkInfo,
    CompareRequest,
    CompareResponse,
    StrategyCompareResult,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UploadResponse,
)
from app.config import settings
from app.core.chunkers import (
    ChunkStrategy,
    STRATEGY_DESCRIPTIONS,
    chunk_fixed_size,
    chunk_recursive,
    chunk_sentence,
    chunk_token,
    chunk_semantic,
    chunk_document_aware,
    chunk_hierarchical,
)
from app.core.document_parser import parse_document
from app.core.embeddings import (
    embed_texts,
    embed_query,
    list_available_models,
)
from app.core.metrics import compute_metrics, compare_strategy_metrics
from app.core.vector_store import (
    create_session,
    delete_session,
    get_session,
    list_sessions,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_chunker(req: ChunkRequest, text: str):
    """Dispatch to the correct chunker based on strategy."""
    strategy = ChunkStrategy(req.strategy)

    if strategy == ChunkStrategy.FIXED_SIZE:
        return chunk_fixed_size(text, chunk_size=req.chunk_size, overlap=req.overlap)

    elif strategy == ChunkStrategy.RECURSIVE:
        return chunk_recursive(text, chunk_size=req.chunk_size, overlap=req.overlap)

    elif strategy == ChunkStrategy.SENTENCE:
        return chunk_sentence(
            text,
            sentences_per_chunk=req.sentences_per_chunk,
            overlap_sentences=req.overlap_sentences,
        )

    elif strategy == ChunkStrategy.TOKEN:
        return chunk_token(
            text,
            max_tokens=req.max_tokens,
            overlap_tokens=req.overlap_tokens,
        )

    elif strategy == ChunkStrategy.SEMANTIC:
        def _embed_fn(sentences):
            return embed_texts(sentences, model_name=req.embedding_model)

        return chunk_semantic(
            text,
            chunk_size=req.chunk_size,
            overlap=req.overlap,
            similarity_threshold=req.similarity_threshold,
            embedding_fn=_embed_fn,
        )

    elif strategy == ChunkStrategy.DOCUMENT_AWARE:
        return chunk_document_aware(text, chunk_size=req.chunk_size, overlap=req.overlap)

    elif strategy == ChunkStrategy.HIERARCHICAL:
        return chunk_hierarchical(
            text,
            parent_chunk_size=req.parent_chunk_size,
            child_chunk_size=req.child_chunk_size,
            overlap=req.overlap,
        )

    raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy}")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        active_sessions=len(list_sessions()),
    )


@router.get("/api/models", response_model=ModelsResponse, tags=["Models"])
async def get_models():
    """Return all available embedding models with metadata."""
    raw = list_available_models()
    models = [ModelInfo(**m) for m in raw]
    return ModelsResponse(models=models, default_model=settings.default_embedding_model)


@router.get("/api/strategies", tags=["Chunking"])
async def get_strategies():
    """Return all available chunking strategies with descriptions."""
    return {
        "strategies": [
            {
                "id": s.value,
                "name": s.value.replace("_", " ").title(),
                "description": STRATEGY_DESCRIPTIONS[s],
            }
            for s in ChunkStrategy
        ]
    }


@router.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF, DOCX, MD, HTML, TXT, code).
    Returns parsed text and a session_id for subsequent operations.
    """
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    content = await file.read()

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.max_upload_size_mb} MB limit",
        )

    try:
        text, doc_type = parse_document(content, file.filename or "upload.txt")
    except Exception as exc:
        logger.error(f"Document parsing failed: {exc}")
        raise HTTPException(status_code=422, detail=str(exc))

    if not text.strip():
        raise HTTPException(status_code=422, detail="Document appears to be empty after parsing")

    # Create a placeholder session (indexed later on /chunk)
    session_id = create_session(settings.default_embedding_model)

    # Store raw text on the session for later retrieval
    store = get_session(session_id)
    store._raw_text = text  # type: ignore[attr-defined]
    store._doc_type = doc_type  # type: ignore[attr-defined]

    return UploadResponse(
        session_id=session_id,
        filename=file.filename or "upload.txt",
        doc_type=doc_type,
        char_count=len(text),
        preview=text[:500],
        full_text=text,
        message="Document parsed successfully. Use /api/chunk to chunk and index.",
    )


@router.post("/api/chunk", response_model=ChunkResponse, tags=["Chunking"])
async def chunk_and_index(req: ChunkRequest):
    """
    Chunk text with the chosen strategy, embed all chunks, index them,
    and return chunks + full metrics report.

    If session_id is provided in metadata the existing session is reused;
    otherwise a new session is created.
    """
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text cannot be empty")

    try:
        # Run chunker
        chunks = _run_chunker(req, text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Chunking failed: {exc}")

    if not chunks:
        raise HTTPException(status_code=422, detail="No chunks produced. Try different parameters.")

    try:
        # Embed chunks
        chunk_texts = [c.text for c in chunks]
        embeddings = embed_texts(chunk_texts, model_name=req.embedding_model)
    except Exception as exc:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}")

    # Create session and index
    session_id = create_session(req.embedding_model)
    store = get_session(session_id)
    store.index_chunks(chunks, embeddings)

    # Compute metrics
    metrics = compute_metrics(
        chunks=chunks,
        original_text=text,
        embeddings=embeddings,
        target_chunk_size=req.chunk_size,
        doc_type=req.doc_type,
        strategy_used=req.strategy,
    )

    chunk_infos = [ChunkInfo(**c.to_dict()) for c in chunks]

    return ChunkResponse(
        chunks=chunk_infos,
        total_chunks=len(chunks),
        strategy=req.strategy,
        embedding_model=req.embedding_model,
        metrics=metrics,
        session_id=session_id,
    )


@router.post("/api/search", response_model=SearchResponse, tags=["Search"])
async def search(req: SearchRequest):
    """
    Run dense, sparse, or hybrid search within an indexed session.
    """
    store = get_session(req.session_id)
    if store is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session {req.session_id!r} not found. Please chunk and index first.",
        )

    if store.chunk_count() == 0:
        raise HTTPException(status_code=422, detail="Session has no indexed chunks.")

    try:
        query_emb = embed_query(req.query, model_name=store.model_name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query embedding failed: {exc}")

    try:
        top_k = min(req.top_k, store.chunk_count())

        if req.search_type == "dense":
            raw_results = store.dense_search(query_emb, top_k=top_k)
        elif req.search_type == "sparse":
            raw_results = store.sparse_search(req.query, top_k=top_k)
        else:  # hybrid
            raw_results = store.hybrid_search(
                query=req.query,
                query_embedding=query_emb,
                top_k=top_k,
                alpha=req.alpha,
            )
    except Exception as exc:
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    results = [SearchResultItem(**r.to_dict()) for r in raw_results]

    return SearchResponse(
        query=req.query,
        search_type=req.search_type,
        results=results,
        total_results=len(results),
        session_id=req.session_id,
    )


@router.post("/api/compare", response_model=CompareResponse, tags=["Chunking"])
async def compare_strategies(req: CompareRequest):
    """
    Run multiple chunking strategies on the same text and return a
    side-by-side metrics comparison with an overall winner.
    """
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text cannot be empty")

    valid_strategies = {s.value for s in ChunkStrategy}
    invalid = set(req.strategies) - valid_strategies
    if invalid:
        raise HTTPException(status_code=422, detail=f"Unknown strategies: {invalid}")

    all_metrics: List[Dict] = []
    strategy_results: List[StrategyCompareResult] = []

    for strategy_name in req.strategies:
        try:
            chunk_req = ChunkRequest(
                text=text,
                strategy=strategy_name,
                chunk_size=req.chunk_size,
                overlap=req.overlap,
                embedding_model=req.embedding_model,
                doc_type=req.doc_type,
            )
            chunks = _run_chunker(chunk_req, text)

            if not chunks:
                continue

            chunk_texts = [c.text for c in chunks]
            embeddings = embed_texts(chunk_texts, model_name=req.embedding_model)

            metrics = compute_metrics(
                chunks=chunks,
                original_text=text,
                embeddings=embeddings,
                target_chunk_size=req.chunk_size,
                doc_type=req.doc_type,
                strategy_used=strategy_name,
            )
            all_metrics.append(metrics)

            strategy_results.append(
                StrategyCompareResult(
                    strategy=strategy_name,
                    chunk_count=metrics["chunk_count"],
                    avg_char_length=metrics["avg_char_length"],
                    chunk_size_cv=metrics["chunk_size_cv"],
                    semantic_cohesion_score=metrics["semantic_cohesion_score"],
                    coverage_pct=metrics["coverage_pct"],
                    overall_quality_score=metrics["overall_quality_score"],
                    quality_grade=metrics["quality_grade"],
                    chunks_preview=[c.text[:120] for c in chunks[:3]],
                )
            )

        except Exception as exc:
            logger.warning(f"Strategy {strategy_name} failed during compare: {exc}")
            continue

    if not strategy_results:
        raise HTTPException(status_code=500, detail="All strategies failed. Check your input text.")

    comparison = compare_strategy_metrics(all_metrics)
    best = comparison.get("best_strategy", strategy_results[0].strategy)

    # Find recommendation reason from best strategy's metrics
    best_metrics = next(
        (m for m in all_metrics if m.get("strategy_used") == best),
        all_metrics[0],
    )

    return CompareResponse(
        results=strategy_results,
        best_strategy=best,
        best_quality_score=comparison.get("best_quality_score", 0.0),
        recommendation_reason=best_metrics.get("recommendation_reason", ""),
        doc_type=req.doc_type,
    )


@router.delete("/api/session/{session_id}", tags=["System"])
async def remove_session(session_id: str):
    """Delete a session and free its resources."""
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
    return {"message": f"Session {session_id} deleted", "success": True}


@router.get("/api/session/{session_id}/info", tags=["System"])
async def session_info(session_id: str):
    """Return metadata about an active session."""
    store = get_session(session_id)
    if store is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
    return {
        "session_id": session_id,
        "model_name": store.model_name,
        "chunk_count": store.chunk_count(),
    }
