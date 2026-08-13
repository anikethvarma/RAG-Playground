"""
RAG Chunking Metrics Engine

Computes quantitative quality signals for a set of chunks and suggests
the best-fit chunking strategy for the input document.

Metrics computed
----------------
  chunk_count             : total number of chunks
  avg_char_length         : mean character length per chunk
  std_char_length         : standard deviation of character length
  min_char_length         : shortest chunk (characters)
  max_char_length         : longest chunk (characters)
  avg_token_count         : mean token count per chunk
  std_token_count         : std dev of token count
  coverage_ratio          : fraction of original text characters covered
  semantic_coherence      : mean cosine similarity between adjacent chunk embeddings
  semantic_cohesion_score : 0-100 score derived from coherence
  overlap_ratio           : estimated redundancy between consecutive chunks
  chunk_size_cv           : coefficient of variation (std/mean) — lower = more uniform
  information_density     : unique word ratio per chunk (avg)
  short_chunk_ratio       : fraction of chunks below 50 chars (noise indicator)
  long_chunk_ratio        : fraction above 2× target size (overflow indicator)
  strategy_recommendation : suggested best strategy given the metrics + doc type
  strategy_scores         : per-strategy suitability scores (0-100)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

from app.core.chunkers import Chunk, ChunkStrategy


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------


def compute_metrics(
    chunks: List[Chunk],
    original_text: str,
    embeddings: Optional[np.ndarray] = None,
    target_chunk_size: int = 512,
    doc_type: str = "text",
    strategy_used: Optional[str] = None,
) -> Dict:
    """
    Compute a full metrics report for a list of chunks.

    Parameters
    ----------
    chunks          : output from any chunker
    original_text   : the full source text (for coverage)
    embeddings      : (N, D) array aligned with chunks — used for semantic coherence
    target_chunk_size : the chunk_size parameter used (characters)
    doc_type        : 'text' | 'markdown' | 'code' | 'pdf' | 'html'
    strategy_used   : name of the strategy that produced these chunks

    Returns
    -------
    dict with all metrics + strategy_recommendation
    """
    if not chunks:
        return _empty_metrics()

    char_lengths = np.array([len(c.text) for c in chunks], dtype=float)
    token_counts = np.array([c.token_count for c in chunks], dtype=float)

    # --- Basic size stats ---
    avg_char = float(np.mean(char_lengths))
    std_char = float(np.std(char_lengths))
    min_char = float(np.min(char_lengths))
    max_char = float(np.max(char_lengths))
    avg_tok = float(np.mean(token_counts)) if token_counts.sum() > 0 else 0.0
    std_tok = float(np.std(token_counts)) if token_counts.sum() > 0 else 0.0

    # --- Coverage ---
    covered_chars = sum(len(c.text) for c in chunks)
    coverage_ratio = min(covered_chars / max(len(original_text), 1), 1.0)

    # --- Size uniformity ---
    chunk_size_cv = std_char / avg_char if avg_char > 0 else 0.0

    # --- Short / long chunk ratios ---
    short_threshold = 50
    long_threshold = target_chunk_size * 2
    short_ratio = float(np.mean(char_lengths < short_threshold))
    long_ratio = float(np.mean(char_lengths > long_threshold))

    # --- Information density (unique token ratio) ---
    density_scores = []
    for c in chunks:
        words = c.text.lower().split()
        if words:
            density_scores.append(len(set(words)) / len(words))
    avg_density = float(np.mean(density_scores)) if density_scores else 0.0

    # --- Overlap / redundancy estimate ---
    overlap_ratio = _estimate_overlap(chunks)

    # --- Semantic coherence (requires embeddings) ---
    semantic_coherence = 0.0
    cohesion_score = 0.0
    if embeddings is not None and len(embeddings) >= 2:
        try:
            emb = np.array(embeddings, dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1e-9, norms)
            normed = emb / norms
            sims = (normed[:-1] * normed[1:]).sum(axis=1)
            semantic_coherence = float(np.mean(sims))
            # Map [-1, 1] → [0, 100]
            cohesion_score = round((semantic_coherence + 1) / 2 * 100, 1)
        except Exception as exc:
            logger.warning(f"Coherence computation failed: {exc}")

    # --- Per-strategy suitability scores ---
    strategy_scores = _score_strategies(
        doc_type=doc_type,
        avg_char=avg_char,
        std_char=std_char,
        chunk_size_cv=chunk_size_cv,
        semantic_coherence=semantic_coherence,
        short_ratio=short_ratio,
        long_ratio=long_ratio,
        chunk_count=len(chunks),
        original_len=len(original_text),
        target_chunk_size=target_chunk_size,
    )

    best_strategy = max(strategy_scores, key=strategy_scores.get)

    # --- Quality grade ---
    quality_score = _overall_quality_score(
        coverage_ratio=coverage_ratio,
        chunk_size_cv=chunk_size_cv,
        short_ratio=short_ratio,
        long_ratio=long_ratio,
        cohesion_score=cohesion_score,
        avg_density=avg_density,
    )

    return {
        # Counts
        "chunk_count": len(chunks),
        # Size stats
        "avg_char_length": round(avg_char, 1),
        "std_char_length": round(std_char, 1),
        "min_char_length": int(min_char),
        "max_char_length": int(max_char),
        # Token stats
        "avg_token_count": round(avg_tok, 1),
        "std_token_count": round(std_tok, 1),
        # Coverage
        "coverage_ratio": round(coverage_ratio, 4),
        "coverage_pct": round(coverage_ratio * 100, 1),
        # Uniformity
        "chunk_size_cv": round(chunk_size_cv, 4),
        "uniformity_score": round(max(0.0, 1 - chunk_size_cv) * 100, 1),
        # Quality flags
        "short_chunk_ratio": round(short_ratio, 4),
        "long_chunk_ratio": round(long_ratio, 4),
        # Redundancy
        "overlap_ratio": round(overlap_ratio, 4),
        # Density
        "avg_information_density": round(avg_density, 4),
        # Semantic coherence
        "semantic_coherence": round(semantic_coherence, 4),
        "semantic_cohesion_score": cohesion_score,
        # Overall quality
        "overall_quality_score": quality_score,
        "quality_grade": _grade(quality_score),
        # Strategy recommendation
        "strategy_scores": {k: round(v, 1) for k, v in strategy_scores.items()},
        "strategy_recommendation": best_strategy,
        "recommendation_reason": _recommendation_reason(
            best_strategy, doc_type, strategy_scores
        ),
        # Context
        "doc_type": doc_type,
        "strategy_used": strategy_used,
        "target_chunk_size": target_chunk_size,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_metrics() -> Dict:
    return {
        "chunk_count": 0,
        "avg_char_length": 0,
        "std_char_length": 0,
        "min_char_length": 0,
        "max_char_length": 0,
        "avg_token_count": 0,
        "std_token_count": 0,
        "coverage_ratio": 0,
        "coverage_pct": 0,
        "chunk_size_cv": 0,
        "uniformity_score": 0,
        "short_chunk_ratio": 0,
        "long_chunk_ratio": 0,
        "overlap_ratio": 0,
        "avg_information_density": 0,
        "semantic_coherence": 0,
        "semantic_cohesion_score": 0,
        "overall_quality_score": 0,
        "quality_grade": "N/A",
        "strategy_scores": {},
        "strategy_recommendation": "recursive",
        "recommendation_reason": "No chunks to analyse.",
        "doc_type": "text",
        "strategy_used": None,
        "target_chunk_size": 512,
    }


def _estimate_overlap(chunks: List[Chunk]) -> float:
    """
    Estimate textual overlap ratio between consecutive chunks.
    Uses 4-gram overlap as a proxy.
    """
    if len(chunks) < 2:
        return 0.0

    overlap_scores = []
    for a, b in zip(chunks[:-1], chunks[1:]):
        a_grams = set(_ngrams(a.text, 4))
        b_grams = set(_ngrams(b.text, 4))
        if not a_grams or not b_grams:
            overlap_scores.append(0.0)
            continue
        intersection = a_grams & b_grams
        overlap_scores.append(len(intersection) / min(len(a_grams), len(b_grams)))

    return float(np.mean(overlap_scores))


def _ngrams(text: str, n: int) -> List[str]:
    words = text.lower().split()
    return [" ".join(words[i: i + n]) for i in range(len(words) - n + 1)]


def _score_strategies(
    doc_type: str,
    avg_char: float,
    std_char: float,
    chunk_size_cv: float,
    semantic_coherence: float,
    short_ratio: float,
    long_ratio: float,
    chunk_count: int,
    original_len: int,
    target_chunk_size: int,
) -> Dict[str, float]:
    """
    Heuristic scoring model.  Returns a 0-100 score per strategy reflecting
    how well-suited it is to the document characteristics.
    """
    scores: Dict[str, float] = {
        ChunkStrategy.FIXED_SIZE: 60.0,
        ChunkStrategy.RECURSIVE: 65.0,
        ChunkStrategy.SENTENCE: 60.0,
        ChunkStrategy.TOKEN: 65.0,
        ChunkStrategy.SEMANTIC: 60.0,
        ChunkStrategy.DOCUMENT_AWARE: 50.0,
        ChunkStrategy.HIERARCHICAL: 55.0,
    }

    # --- Document type signals ---
    if doc_type in ("markdown", "html"):
        scores[ChunkStrategy.DOCUMENT_AWARE] += 25
        scores[ChunkStrategy.HIERARCHICAL] += 10
        scores[ChunkStrategy.FIXED_SIZE] -= 10

    if doc_type == "code":
        scores[ChunkStrategy.DOCUMENT_AWARE] += 30
        scores[ChunkStrategy.FIXED_SIZE] -= 15
        scores[ChunkStrategy.SENTENCE] -= 20
        scores[ChunkStrategy.SEMANTIC] -= 5

    if doc_type == "pdf":
        scores[ChunkStrategy.RECURSIVE] += 10
        scores[ChunkStrategy.SENTENCE] += 5
        scores[ChunkStrategy.SEMANTIC] += 10

    # --- Document length signals ---
    if original_len > 50_000:
        # Large docs: prefer token-exact or hierarchical
        scores[ChunkStrategy.TOKEN] += 15
        scores[ChunkStrategy.HIERARCHICAL] += 12
        scores[ChunkStrategy.SEMANTIC] -= 5  # expensive
    elif original_len < 2_000:
        # Short docs: sentence works fine
        scores[ChunkStrategy.SENTENCE] += 10
        scores[ChunkStrategy.FIXED_SIZE] += 5
        scores[ChunkStrategy.HIERARCHICAL] -= 10

    # --- Chunk uniformity ---
    if chunk_size_cv < 0.2:
        # Already uniform → fixed and token are efficient
        scores[ChunkStrategy.FIXED_SIZE] += 8
        scores[ChunkStrategy.TOKEN] += 8
    elif chunk_size_cv > 0.6:
        # High variance → semantic or recursive better
        scores[ChunkStrategy.SEMANTIC] += 12
        scores[ChunkStrategy.RECURSIVE] += 8

    # --- Semantic coherence signals ---
    if semantic_coherence > 0.7:
        # Very coherent chunks → current strategy is good
        scores[ChunkStrategy.SEMANTIC] += 15
    elif semantic_coherence < 0.3:
        # Low coherence → boundaries not meaningful
        scores[ChunkStrategy.RECURSIVE] += 8
        scores[ChunkStrategy.TOKEN] += 8

    # --- Short chunk noise ---
    if short_ratio > 0.15:
        scores[ChunkStrategy.RECURSIVE] += 10
        scores[ChunkStrategy.SENTENCE] += 8
        scores[ChunkStrategy.FIXED_SIZE] -= 12

    # --- Long chunk overflow ---
    if long_ratio > 0.15:
        scores[ChunkStrategy.TOKEN] += 12
        scores[ChunkStrategy.RECURSIVE] += 8
        scores[ChunkStrategy.FIXED_SIZE] += 5

    # Clamp to [0, 100]
    return {k: max(0.0, min(100.0, v)) for k, v in scores.items()}


def _overall_quality_score(
    coverage_ratio: float,
    chunk_size_cv: float,
    short_ratio: float,
    long_ratio: float,
    cohesion_score: float,
    avg_density: float,
) -> float:
    """Weighted composite quality score 0–100."""
    coverage_score = coverage_ratio * 100           # weight 25%
    uniformity = max(0, 1 - chunk_size_cv) * 100    # weight 20%
    noise_penalty = (1 - short_ratio) * 100         # weight 15%
    overflow_penalty = (1 - long_ratio) * 100       # weight 15%
    coherence = cohesion_score                       # weight 15%
    density = avg_density * 100                      # weight 10%

    score = (
        0.25 * coverage_score
        + 0.20 * uniformity
        + 0.15 * noise_penalty
        + 0.15 * overflow_penalty
        + 0.15 * coherence
        + 0.10 * density
    )
    return round(min(100.0, max(0.0, score)), 1)


def _grade(score: float) -> str:
    if score >= 85:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 55:
        return "C"
    elif score >= 40:
        return "D"
    else:
        return "F"


def _recommendation_reason(
    strategy: str,
    doc_type: str,
    scores: Dict[str, float],
) -> str:
    reasons = {
        ChunkStrategy.FIXED_SIZE: (
            "Fixed-size chunking is optimal here: the document is short, "
            "uniform in style, and chunk boundaries at fixed intervals cause "
            "minimal semantic disruption."
        ),
        ChunkStrategy.RECURSIVE: (
            "Recursive splitting is the best fit: it respects natural paragraph "
            "and sentence boundaries, handles variable-length sections, and "
            "produces low noise with good coverage."
        ),
        ChunkStrategy.SENTENCE: (
            "Sentence-based chunking suits this document well: the prose is "
            "continuous and well-structured, making complete sentence groups "
            "ideal retrieval units for Q&A."
        ),
        ChunkStrategy.TOKEN: (
            "Token-based splitting is recommended: the document is long and "
            "token-exact boundaries prevent context-window overflows in downstream LLM calls."
        ),
        ChunkStrategy.SEMANTIC: (
            "Semantic chunking is the top choice: the document has varied topic "
            "density and embedding-guided boundaries produce topically coherent "
            "chunks that improve retrieval precision."
        ),
        ChunkStrategy.DOCUMENT_AWARE: (
            "Document-aware chunking is ideal: the file has clear structural "
            "markers (headers, code blocks) that should be preserved as atomic "
            "retrieval units."
        ),
        ChunkStrategy.HIERARCHICAL: (
            "Hierarchical chunking fits best: the document is long with natural "
            "parent-child structure, enabling both coarse and fine-grained "
            "retrieval at different granularities."
        ),
    }

    # Add doc-type context
    doc_note = {
        "markdown": " The Markdown structure further reinforces this choice.",
        "code": " Code file structure makes structural boundaries critical.",
        "pdf": " PDF documents often have irregular formatting; this strategy handles it well.",
        "html": " HTML documents benefit strongly from structure-aware parsing.",
    }.get(doc_type, "")

    base = reasons.get(strategy, "This strategy best matches the document's characteristics.")
    return base + doc_note


# ---------------------------------------------------------------------------
# Compare multiple strategies side-by-side
# ---------------------------------------------------------------------------


def compare_strategy_metrics(
    results: List[Dict],
) -> Dict:
    """
    Given a list of metric dicts (one per strategy), produce a comparison
    table and overall winner.
    """
    if not results:
        return {}

    comparison = {}
    best_strategy = None
    best_quality = -1.0

    for r in results:
        strategy = r.get("strategy_used", "unknown")
        comparison[strategy] = {
            "chunk_count": r["chunk_count"],
            "avg_char_length": r["avg_char_length"],
            "chunk_size_cv": r["chunk_size_cv"],
            "semantic_cohesion_score": r["semantic_cohesion_score"],
            "coverage_pct": r["coverage_pct"],
            "overall_quality_score": r["overall_quality_score"],
            "quality_grade": r["quality_grade"],
        }
        if r["overall_quality_score"] > best_quality:
            best_quality = r["overall_quality_score"]
            best_strategy = strategy

    return {
        "comparison": comparison,
        "best_strategy": best_strategy,
        "best_quality_score": best_quality,
    }
