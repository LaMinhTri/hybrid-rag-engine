"""Pydantic schemas for chunks, retrieval results, and API requests/responses."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalMode(str, Enum):
    HYBRID = "hybrid"
    VECTOR = "vector"
    BM25 = "bm25"


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str = Field(..., min_length=1)
    source: str
    page: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    total_pages: int | None = Field(default=None, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    score: float
    vector_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    vector_score: float | None = None
    bm25_score: float | None = None


class Citation(BaseModel):
    source: str
    page: int = Field(..., ge=1)
    chunk_id: str
    snippet: str


class HealthResponse(BaseModel):
    status: str = "ok"
    qdrant_path: str
    collection_name: str
    indexed_chunks: int = Field(..., ge=0)
    sources: list[str] = Field(default_factory=list)
    embedding_model: str
    gemini_model: str
    gemini_configured: bool


class IngestRequest(BaseModel):
    data_dir: str | None = None
    file_paths: list[str] | None = None
    chunk_size: int | None = Field(default=None, gt=0)
    chunk_overlap: int | None = Field(default=None, ge=0)
    recreate_collection: bool = False


class IngestResponse(BaseModel):
    files_processed: int = Field(..., ge=0)
    pages_processed: int = Field(..., ge=0)
    chunks_indexed: int = Field(..., ge=0)
    total_indexed_chunks: int = Field(..., ge=0)
    sources: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.HYBRID
    generate_answer: bool = True
    source_filter: str | None = None


class QueryResponse(BaseModel):
    query: str
    mode: RetrievalMode
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    results: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
