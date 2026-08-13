"""
Pydantic request / response schemas for the RAG Playground API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


class ChunkRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to chunk")
    strategy: str = Field("recursive", description="Chunking strategy name")
    chunk_size: int = Field(512, ge=50, le=8192, description="Target chunk size (chars or tokens)")
    overlap: int = Field(64, ge=0, le=2048, description="Overlap between consecutive chunks")
    sentences_per_chunk: int = Field(5, ge=1, le=50, description="For sentence strategy: sentences per chunk")
    overlap_sentences: int = Field(1, ge=0, le=10, description="For sentence strategy: overlap sentences")
    max_tokens: int = Field(256, ge=32, le=4096, description="For token strategy: max tokens per chunk")
    overlap_tokens: int = Field(32, ge=0, le=512, description="For token strategy: overlap tokens")
    parent_chunk_size: int = Field(1024, ge=100, le=16384, description="For hierarchical: parent size")
    child_chunk_size: int = Field(256, ge=32, le=4096, description="For hierarchical: child size")
    similarity_threshold: float = Field(0.5, ge=0.0, le=1.0, description="For semantic: boundary threshold")
    embedding_model: str = Field("all-MiniLM-L6-v2", description="Model for semantic chunking + embeddings")
    doc_type: str = Field("text", description="Document type hint")

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        valid = {"fixed_size", "recursive", "sentence", "token", "semantic", "document_aware", "hierarchical"}
        if v not in valid:
            raise ValueError(f"strategy must be one of {sorted(valid)}")
        return v


class ChunkInfo(BaseModel):
    index: int
    text: str
    start_char: int
    end_char: int
    token_count: int
    char_count: int
    metadata: Dict[str, Any] = {}


class ChunkResponse(BaseModel):
    chunks: List[ChunkInfo]
    total_chunks: int
    strategy: str
    embedding_model: str
    metrics: Dict[str, Any]
    session_id: str


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    doc_type: str
    char_count: int
    preview: str
    full_text: str
    message: str


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    session_id: str = Field(..., description="Session ID from a prior chunk+index operation")
    query: str = Field(..., min_length=1, max_length=2000, description="Search query")
    search_type: str = Field("dense", description="dense | sparse | hybrid")
    top_k: int = Field(5, ge=1, le=50, description="Number of results to return")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Hybrid: weight for dense (0=sparse, 1=dense)")

    @field_validator("search_type")
    @classmethod
    def validate_search_type(cls, v: str) -> str:
        valid = {"dense", "sparse", "hybrid"}
        if v not in valid:
            raise ValueError(f"search_type must be one of {sorted(valid)}")
        return v


class SearchResultItem(BaseModel):
    chunk_index: int
    text: str
    score: float
    rank: int
    search_type: str
    metadata: Dict[str, Any] = {}


class SearchResponse(BaseModel):
    query: str
    search_type: str
    results: List[SearchResultItem]
    total_results: int
    session_id: str


# ---------------------------------------------------------------------------
# Compare strategies
# ---------------------------------------------------------------------------


class CompareRequest(BaseModel):
    text: str = Field(..., min_length=1)
    strategies: List[str] = Field(
        default=["fixed_size", "recursive", "sentence", "semantic"],
        description="List of strategies to compare",
    )
    chunk_size: int = Field(512, ge=50, le=8192)
    overlap: int = Field(64, ge=0, le=2048)
    embedding_model: str = Field("all-MiniLM-L6-v2")
    doc_type: str = Field("text")


class StrategyCompareResult(BaseModel):
    strategy: str
    chunk_count: int
    avg_char_length: float
    chunk_size_cv: float
    semantic_cohesion_score: float
    coverage_pct: float
    overall_quality_score: float
    quality_grade: str
    chunks_preview: List[str]  # first 3 chunk texts


class CompareResponse(BaseModel):
    results: List[StrategyCompareResult]
    best_strategy: str
    best_quality_score: float
    recommendation_reason: str
    doc_type: str


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------


class ModelInfo(BaseModel):
    model_name: str
    description: str
    dim: Any
    max_seq_length: Any
    size_mb: Any
    language: str
    hf_id: str
    cached: bool


class ModelsResponse(BaseModel):
    models: List[ModelInfo]
    default_model: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    version: str
    active_sessions: int
