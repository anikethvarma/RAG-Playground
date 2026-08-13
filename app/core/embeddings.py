"""
Embedding service supporting multiple sentence-transformer models.

Features:
  - Lazy model loading with an in-process LRU cache (max 3 models)
  - Batch encoding with configurable batch size
  - Normalised embeddings for cosine similarity
  - Model info (dimension, max sequence length, size estimate)
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import List, Optional

import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, dict] = {
    "all-MiniLM-L6-v2": {
        "description": "Fast & lightweight (22 M params). Great all-rounder for English.",
        "dim": 384,
        "max_seq": 256,
        "size_mb": 90,
        "language": "en",
        "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
    },
    "all-MiniLM-L12-v2": {
        "description": "Slightly deeper than L6. Better quality, still fast.",
        "dim": 384,
        "max_seq": 256,
        "size_mb": 120,
        "language": "en",
        "hf_id": "sentence-transformers/all-MiniLM-L12-v2",
    },
    "all-mpnet-base-v2": {
        "description": "High quality English model (110 M params). Best for precision retrieval.",
        "dim": 768,
        "max_seq": 384,
        "size_mb": 420,
        "language": "en",
        "hf_id": "sentence-transformers/all-mpnet-base-v2",
    },
    "multi-qa-MiniLM-L6-cos-v1": {
        "description": "Tuned for question-answer retrieval. Optimised cosine similarity.",
        "dim": 384,
        "max_seq": 512,
        "size_mb": 90,
        "language": "en",
        "hf_id": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    },
    "paraphrase-multilingual-MiniLM-L12-v2": {
        "description": "Multilingual (50+ languages). Good for non-English documents.",
        "dim": 384,
        "max_seq": 128,
        "size_mb": 470,
        "language": "multilingual",
        "hf_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    },
    "BAAI/bge-small-en-v1.5": {
        "description": "BGE small – top MTEB score for its size class.",
        "dim": 384,
        "max_seq": 512,
        "size_mb": 130,
        "language": "en",
        "hf_id": "BAAI/bge-small-en-v1.5",
    },
    "BAAI/bge-base-en-v1.5": {
        "description": "BGE base – excellent retrieval benchmark results.",
        "dim": 768,
        "max_seq": 512,
        "size_mb": 430,
        "language": "en",
        "hf_id": "BAAI/bge-base-en-v1.5",
    },
}


# ---------------------------------------------------------------------------
# LRU model cache
# ---------------------------------------------------------------------------

_MAX_CACHED_MODELS = 3
_model_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()


def _load_model(model_name: str):
    """Load a SentenceTransformer model, evicting LRU if cache is full."""
    from sentence_transformers import SentenceTransformer  # lazy import

    # Resolve to HF id if in registry
    hf_id = MODEL_REGISTRY.get(model_name, {}).get("hf_id", model_name)

    with _cache_lock:
        if model_name in _model_cache:
            _model_cache.move_to_end(model_name)
            return _model_cache[model_name]

        if len(_model_cache) >= _MAX_CACHED_MODELS:
            evicted, _ = _model_cache.popitem(last=False)
            logger.info(f"Evicted model from cache: {evicted}")

        logger.info(f"Loading embedding model: {hf_id}")
        model = SentenceTransformer(hf_id)
        _model_cache[model_name] = model
        logger.info(f"Model loaded: {model_name}")
        return model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def embed_texts(
    texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    normalize: bool = True,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Embed a list of texts using the specified model.

    Returns:
        np.ndarray of shape (len(texts), embedding_dim)
    """
    if not texts:
        return np.empty((0, get_model_dim(model_name)))

    model = _load_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return np.array(embeddings, dtype=np.float32)


def embed_query(
    query: str,
    model_name: str = "all-MiniLM-L6-v2",
    normalize: bool = True,
) -> np.ndarray:
    """Embed a single query string. Returns shape (dim,)."""
    result = embed_texts([query], model_name=model_name, normalize=normalize)
    return result[0]


def get_model_dim(model_name: str) -> int:
    """Return embedding dimension for a model (from registry or by loading)."""
    info = MODEL_REGISTRY.get(model_name)
    if info:
        return info["dim"]
    # Load to inspect
    model = _load_model(model_name)
    return model.get_sentence_embedding_dimension()


def get_model_info(model_name: str) -> dict:
    """Return registry metadata for the requested model."""
    base = MODEL_REGISTRY.get(model_name, {})
    return {
        "model_name": model_name,
        "description": base.get("description", "Custom model"),
        "dim": base.get("dim", "unknown"),
        "max_seq_length": base.get("max_seq", "unknown"),
        "size_mb": base.get("size_mb", "unknown"),
        "language": base.get("language", "unknown"),
        "hf_id": base.get("hf_id", model_name),
        "cached": model_name in _model_cache,
    }


def list_available_models() -> List[dict]:
    """Return metadata list for all registered models."""
    return [get_model_info(name) for name in MODEL_REGISTRY]


def warmup_model(model_name: str) -> None:
    """Pre-load a model into cache with a dummy encode."""
    _load_model(model_name)
    embed_texts(["warmup"], model_name=model_name)
    logger.info(f"Model warmed up: {model_name}")
