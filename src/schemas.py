"""Pydantic v2 data models for ingestion, hybrid retrieval, and API contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    """Supported retrieval strategies."""

    HYBRID = "hybrid"
    VECTOR = "vector"
    BM25 = "bm25"


class DocumentChunk(BaseModel):
    """A single chunk extracted from a PDF document page."""

    chunk_id: str = Field(..., description="Deterministic UUID identifying this chunk.")
    text: str = Field(..., min_length=1, description="Cleaned chunk text content.")
    source: str = Field(..., description="Source document filename.")
    page: int = Field(..., ge=1, description="1-indexed page number in the source PDF.")
    chunk_index: int = Field(
        ..., ge=0, description="0-indexed chunk position within the page."
    )
    total_pages: int | None = Field(
        default=None, ge=1, description="Total number of pages in the source document."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional document or extraction metadata."
    )


class RetrievedChunk(BaseModel):
    """A retrieved document chunk along with ranking and score telemetry."""

    chunk_id: str
    text: str
    source: str
    page: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    score: float = Field(
        ..., description="Primary ranking score (RRF, cosine similarity, or BM25)."
    )
    vector_rank: int | None = Field(
        default=None, ge=1, description="1-indexed rank in vector search results."
    )
    bm25_rank: int | None = Field(
        default=None, ge=1, description="1-indexed rank in BM25 keyword results."
    )
    vector_score: float | None = Field(
        default=None, description="Raw cosine similarity score from Qdrant."
    )
    bm25_score: float | None = Field(
        default=None, description="Raw BM25Okapi relevance score."
    )


class Citation(BaseModel):
    """Structured citation referencing an indexed source page."""

    source: str
    page: int = Field(..., ge=1)
    chunk_id: str
    snippet: str = Field(..., description="Short excerpt from the cited chunk.")


class HealthResponse(BaseModel):
    """Health and readiness telemetry for the API."""

    status: str = "ok"
    qdrant_path: str
    collection_name: str
    indexed_chunks: int = Field(..., ge=0)
    sources: list[str] = Field(default_factory=list)
    embedding_model: str
    gemini_model: str
    gemini_configured: bool


class IngestRequest(BaseModel):
    """Request payload to ingest PDFs from disk."""

    data_dir: str | None = Field(
        default=None,
        description="Optional directory containing PDFs; defaults to configured DATA_DIR.",
    )
    file_paths: list[str] | None = Field(
        default=None,
        description="Optional explicit list of PDF file paths to ingest.",
    )
    chunk_size: int | None = Field(default=None, gt=0)
    chunk_overlap: int | None = Field(default=None, ge=0)
    recreate_collection: bool = Field(
        default=False,
        description="If true, clears the existing Qdrant collection before indexing.",
    )


class IngestResponse(BaseModel):
    """Summary returned after PDF ingestion and indexing."""

    files_processed: int = Field(..., ge=0)
    pages_processed: int = Field(..., ge=0)
    chunks_indexed: int = Field(..., ge=0)
    total_indexed_chunks: int = Field(..., ge=0)
    sources: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """Request payload for hybrid search and optional grounded generation."""

    query: str = Field(..., min_length=1, description="Natural language search query.")
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = Field(
        default=RetrievalMode.HYBRID,
        description="Retrieval strategy: 'hybrid', 'vector', or 'bm25'.",
    )
    generate_answer: bool = Field(
        default=True,
        description="If true, generates a grounded answer via Gemini with citations.",
    )
    source_filter: str | None = Field(
        default=None,
        description="Optional exact source filename filter (e.g., 'manual.pdf').",
    )


class QueryResponse(BaseModel):
    """Search response with ranked chunks, optional grounded answer, and citations."""

    query: str
    mode: RetrievalMode
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    results: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
