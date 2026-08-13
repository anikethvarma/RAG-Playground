"""
Vector store layer built on ChromaDB.

Provides:
  - Session-scoped collections (one per upload session)
  - Dense (cosine) similarity search
  - Sparse BM25 search
  - Hybrid search via Reciprocal Rank Fusion (RRF)
  - Collection lifecycle management
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from app.core.chunkers import Chunk


# ---------------------------------------------------------------------------
# ChromaDB client (singleton)
# ---------------------------------------------------------------------------

_chroma_client = None


def _get_client():
    global _chroma_client
    if _chroma_client is None:
        import chromadb

        _chroma_client = chromadb.Client()  # in-memory for playground
    return _chroma_client


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


class SearchResult:
    def __init__(
        self,
        chunk_index: int,
        text: str,
        score: float,
        rank: int,
        search_type: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.chunk_index = chunk_index
        self.text = text
        self.score = score
        self.rank = rank
        self.search_type = search_type
        self.metadata = metadata or {}

    def to_dict(self) -> dict:
        return {
            "chunk_index": self.chunk_index,
            "text": self.text,
            "score": round(float(self.score), 6),
            "rank": self.rank,
            "search_type": self.search_type,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------


class SessionVectorStore:
    """
    Manages a ChromaDB collection + BM25 index for one playground session.
    Each session is isolated by a unique collection name.
    """

    def __init__(self, session_id: str, model_name: str):
        self.session_id = session_id
        self.model_name = model_name
        self.collection_name = f"rag_session_{session_id.replace('-', '_')}"
        self._chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []
        self._collection = None

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        """Store chunks + embeddings in ChromaDB and build BM25 index."""
        client = _get_client()

        # Delete existing collection if present (re-index)
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass

        self._collection = client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._chunks = chunks
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                **c.metadata,
                "chunk_index": c.index,
                "start_char": c.start_char,
                "end_char": c.end_char,
                "token_count": c.token_count,
            }
            for c in chunks
        ]

        # ChromaDB expects lists of floats
        embeddings_list = embeddings.tolist()

        # Batch insert (ChromaDB has a 5461-item limit per call)
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            self._collection.add(
                ids=ids[i: i + batch_size],
                documents=documents[i: i + batch_size],
                embeddings=embeddings_list[i: i + batch_size],
                metadatas=metadatas[i: i + batch_size],
            )

        # Build BM25 index
        self._tokenized_corpus = [doc.lower().split() for doc in documents]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        logger.info(
            f"Session {self.session_id}: indexed {len(chunks)} chunks "
            f"with model={self.model_name}"
        )

    # ------------------------------------------------------------------
    # Search methods
    # ------------------------------------------------------------------

    def dense_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Cosine similarity search via ChromaDB."""
        if self._collection is None:
            return []

        n_results = min(top_k, len(self._chunks))
        if n_results == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )

        output: List[SearchResult] = []
        docs = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for rank, (doc, dist, meta) in enumerate(zip(docs, distances, metadatas)):
            # ChromaDB cosine distance → similarity
            score = 1.0 - dist
            output.append(
                SearchResult(
                    chunk_index=meta.get("chunk_index", rank),
                    text=doc,
                    score=score,
                    rank=rank + 1,
                    search_type="dense",
                    metadata=meta,
                )
            )

        return output

    def sparse_search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """BM25 keyword search."""
        if self._bm25 is None or not self._chunks:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]

        output: List[SearchResult] = []
        for rank, idx in enumerate(top_indices):
            if idx >= len(self._chunks):
                continue
            output.append(
                SearchResult(
                    chunk_index=int(idx),
                    text=self._chunks[idx].text,
                    score=float(scores[idx]),
                    rank=rank + 1,
                    search_type="sparse",
                    metadata=self._chunks[idx].metadata,
                )
            )

        return output

    def hybrid_search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> List[SearchResult]:
        """
        Hybrid search using Reciprocal Rank Fusion (RRF).

        alpha: weight for dense scores in score fusion (0=sparse only, 1=dense only).
               Applied after RRF to produce a blended final score.
        rrf_k: RRF constant (higher = less penalty for lower ranks).
        """
        fetch_k = min(top_k * 3, len(self._chunks))

        dense_results = self.dense_search(query_embedding, top_k=fetch_k)
        sparse_results = self.sparse_search(query, top_k=fetch_k)

        # Build rank dictionaries: chunk_index → rank
        dense_ranks: Dict[int, int] = {r.chunk_index: r.rank for r in dense_results}
        sparse_ranks: Dict[int, int] = {r.chunk_index: r.rank for r in sparse_results}

        all_indices = set(dense_ranks.keys()) | set(sparse_ranks.keys())

        rrf_scores: Dict[int, float] = {}
        for idx in all_indices:
            dense_rrf = 1.0 / (rrf_k + dense_ranks[idx]) if idx in dense_ranks else 0.0
            sparse_rrf = 1.0 / (rrf_k + sparse_ranks[idx]) if idx in sparse_ranks else 0.0
            rrf_scores[idx] = alpha * dense_rrf + (1 - alpha) * sparse_rrf

        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

        # Build result objects
        dense_map = {r.chunk_index: r for r in dense_results}
        sparse_map = {r.chunk_index: r for r in sparse_results}

        output: List[SearchResult] = []
        for rank, idx in enumerate(sorted_indices):
            source = dense_map.get(idx) or sparse_map.get(idx)
            if source is None:
                continue
            output.append(
                SearchResult(
                    chunk_index=idx,
                    text=source.text,
                    score=rrf_scores[idx],
                    rank=rank + 1,
                    search_type="hybrid",
                    metadata={
                        **source.metadata,
                        "dense_rank": dense_ranks.get(idx),
                        "sparse_rank": sparse_ranks.get(idx),
                        "rrf_score": round(rrf_scores[idx], 8),
                    },
                )
            )

        return output

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def chunk_count(self) -> int:
        return len(self._chunks)

    def get_all_chunks(self) -> List[Chunk]:
        return self._chunks

    def destroy(self) -> None:
        """Delete this session's ChromaDB collection."""
        try:
            _get_client().delete_collection(self.collection_name)
        except Exception:
            pass
        self._chunks = []
        self._bm25 = None


# ---------------------------------------------------------------------------
# Global session registry
# ---------------------------------------------------------------------------

_sessions: Dict[str, SessionVectorStore] = {}
_MAX_SESSIONS = 20  # evict oldest beyond this limit


def create_session(model_name: str) -> str:
    """Create a new vector store session, returns session_id."""
    session_id = str(uuid.uuid4())

    # Evict oldest if limit reached
    if len(_sessions) >= _MAX_SESSIONS:
        oldest_id = next(iter(_sessions))
        _sessions[oldest_id].destroy()
        del _sessions[oldest_id]
        logger.info(f"Evicted oldest session: {oldest_id}")

    _sessions[session_id] = SessionVectorStore(session_id, model_name)
    return session_id


def get_session(session_id: str) -> Optional[SessionVectorStore]:
    return _sessions.get(session_id)


def delete_session(session_id: str) -> bool:
    store = _sessions.pop(session_id, None)
    if store:
        store.destroy()
        return True
    return False


def list_sessions() -> List[str]:
    return list(_sessions.keys())
