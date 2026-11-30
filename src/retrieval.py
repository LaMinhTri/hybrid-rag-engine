"""Hybrid retrieval engine combining Qdrant FastEmbed vectors, BM25Okapi, and RRF."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from src.schemas import DocumentChunk, RetrievalMode, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lightweight CPU-friendly alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists of document IDs using Reciprocal Rank Fusion.

    RRF score for document d across lists L_1 ... L_m:
        score(d) = sum_i (w_i / (k + rank_i(d)))

    where rank_i(d) is the 1-indexed position of d in list L_i.

    Args:
        ranked_lists: Sequence of ranked document ID lists (highest rank first).
        k: Smoothing constant (standard default is 60). Must be > 0.
        weights: Optional per-list weights; defaults to 1.0 for every list.

    Returns:
        List of (doc_id, fused_score) sorted by descending score, then ascending doc_id.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be greater than 0.")

    if weights is not None:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length.")
        if any(w < 0 for w in weights):
            raise ValueError("weights must be non-negative.")
        effective_weights = list(weights)
    else:
        effective_weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = {}

    for weight, ranked_ids in zip(effective_weights, ranked_lists, strict=True):
        if weight == 0.0:
            continue
        seen_in_list: set[str] = set()
        rank = 0
        for doc_id in ranked_ids:
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + (weight / (k + rank))

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """CPU-friendly Hybrid Retriever pairing Qdrant FastEmbed and BM25Okapi via RRF."""

    def __init__(
        self,
        qdrant_path: str = "./qdrant_data",
        collection_name: str = "hybrid_rag_chunks",
        embedding_model: str = "BAAI/bge-small-en",
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        client: QdrantClient | None = None,
    ) -> None:
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

        if client is not None:
            self.client = client
            self._owns_client = False
        else:
            if qdrant_path == ":memory:":
                self.client = QdrantClient(":memory:")
            else:
                Path(qdrant_path).mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=qdrant_path)
            self._owns_client = True

        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._bm25_chunk_ids: list[str] = []
        self._bm25_token_sets: list[set[str]] = []
        self._bm25_index: BM25Okapi | None = None

        self._ensure_collection()
        self._sync_bm25_from_qdrant()

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        if not self.client.collection_exists(self.collection_name):
            embedding_size = self.client.get_embedding_size(self.embedding_model)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, model=%s)",
                self.collection_name,
                embedding_size,
                self.embedding_model,
            )

    @staticmethod
    def _chunk_to_payload(chunk: DocumentChunk) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "source": chunk.source,
            "page": chunk.page,
            "chunk_index": chunk.chunk_index,
            "total_pages": chunk.total_pages,
            "metadata": chunk.metadata,
        }

    @staticmethod
    def _payload_to_chunk(point_id: Any, payload: dict[str, Any]) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=str(payload.get("chunk_id", point_id)),
            text=str(payload["text"]),
            source=str(payload["source"]),
            page=int(payload["page"]),
            chunk_index=int(payload.get("chunk_index", 0)),
            total_pages=(
                int(payload["total_pages"])
                if payload.get("total_pages") is not None
                else None
            ),
            metadata=dict(payload.get("metadata") or {}),
        )

    def _rebuild_bm25_index(self) -> None:
        """Rebuild the in-memory BM25Okapi index from the cached chunk map."""
        if not self._chunks_by_id:
            self._bm25_chunk_ids = []
            self._bm25_token_sets = []
            self._bm25_index = None
            return

        # Deterministic ordering ensures reproducible tie behavior
        sorted_chunks = sorted(
            self._chunks_by_id.values(),
            key=lambda c: (c.source, c.page, c.chunk_index, c.chunk_id),
        )
        self._bm25_chunk_ids = [c.chunk_id for c in sorted_chunks]
        tokenized_corpus = [tokenize(c.text) for c in sorted_chunks]
        self._bm25_token_sets = [set(tokens) for tokens in tokenized_corpus]
        self._bm25_index = BM25Okapi(tokenized_corpus)

    def _sync_bm25_from_qdrant(self) -> None:
        """Hydrate in-memory BM25 state from persisted Qdrant points on startup."""
        self._chunks_by_id.clear()
        if not self.client.collection_exists(self.collection_name):
            self._rebuild_bm25_index()
            return

        next_offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                if not point.payload or "text" not in point.payload:
                    continue
                chunk = self._payload_to_chunk(point.id, point.payload)
                self._chunks_by_id[chunk.chunk_id] = chunk

            if next_offset is None:
                break

        self._rebuild_bm25_index()
        logger.info(
            "Synchronized %d chunks into BM25 index from collection '%s'",
            len(self._chunks_by_id),
            self.collection_name,
        )

    def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        recreate: bool = False,
        batch_size: int = 64,
    ) -> int:
        """Index document chunks into Qdrant (via FastEmbed) and refresh BM25."""
        if recreate and self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            self._chunks_by_id.clear()
            self._ensure_collection()

        if not chunks:
            self._rebuild_bm25_index()
            return 0

        vectors = [
            models.Document(text=chunk.text, model=self.embedding_model)
            for chunk in chunks
        ]
        payloads = [self._chunk_to_payload(chunk) for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]

        self.client.upload_collection(
            collection_name=self.collection_name,
            vectors=vectors,
            payload=payloads,
            ids=ids,
            batch_size=batch_size,
        )

        for chunk in chunks:
            self._chunks_by_id[chunk.chunk_id] = chunk
        self._rebuild_bm25_index()

        logger.info(
            "Indexed %d chunks into '%s' (total indexed: %d)",
            len(chunks),
            self.collection_name,
            len(self._chunks_by_id),
        )
        return len(chunks)

    def search_vector(
        self,
        query: str,
        limit: int = 5,
        source_filter: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Run semantic vector search using Qdrant query_points + FastEmbed."""
        if not query.strip() or self.count() == 0:
            return []

        qdrant_filter = None
        if source_filter:
            qdrant_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source_filter),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=models.Document(text=query, model=self.embedding_model),
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )

        results: list[tuple[DocumentChunk, float]] = []
        for point in response.points:
            if not point.payload:
                continue
            chunk = self._payload_to_chunk(point.id, point.payload)
            results.append((chunk, float(point.score)))
        return results

    def search_bm25(
        self,
        query: str,
        limit: int = 5,
        source_filter: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Run lexical BM25Okapi keyword search over indexed chunks."""
        if self._bm25_index is None or not self._bm25_chunk_ids:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25_index.get_scores(query_tokens)
        scored: list[tuple[DocumentChunk, float]] = []

        for chunk_id, raw_score in zip(self._bm25_chunk_ids, raw_scores, strict=True):
            score = float(raw_score)
            if score <= 0.0:
                continue
            chunk = self._chunks_by_id[chunk_id]
            if source_filter and chunk.source != source_filter:
                continue
            scored.append((chunk, score))

        # On very small corpora (<= 2 chunks), Okapi IDF degenerates to <= 0.0 even on
        # exact matches; fall back to normalized lexical overlap so single-PDF uploads work.
        if not scored and len(self._bm25_chunk_ids) <= 2:
            query_set = set(query_tokens)
            for chunk_id, doc_tokens in zip(
                self._bm25_chunk_ids, self._bm25_token_sets, strict=True
            ):
                overlap = len(query_set & doc_tokens)
                if overlap == 0:
                    continue
                chunk = self._chunks_by_id[chunk_id]
                if source_filter and chunk.source != source_filter:
                    continue
                scored.append((chunk, overlap / len(query_set)))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:limit]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks using hybrid (RRF), vector-only, or BM25-only mode."""
        if top_k <= 0 or not query.strip():
            return []

        if mode == RetrievalMode.VECTOR:
            vec_hits = self.search_vector(
                query=query, limit=top_k, source_filter=source_filter
            )
            return [
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    score=score,
                    vector_rank=rank,
                    vector_score=score,
                )
                for rank, (chunk, score) in enumerate(vec_hits, start=1)
            ]

        if mode == RetrievalMode.BM25:
            bm25_hits = self.search_bm25(
                query=query, limit=top_k, source_filter=source_filter
            )
            return [
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    score=score,
                    bm25_rank=rank,
                    bm25_score=score,
                )
                for rank, (chunk, score) in enumerate(bm25_hits, start=1)
            ]

        # Hybrid mode: gather candidates from both retrievers and fuse with RRF
        candidate_limit = max(top_k * self.candidate_multiplier, 20)
        vec_hits = self.search_vector(
            query=query, limit=candidate_limit, source_filter=source_filter
        )
        bm25_hits = self.search_bm25(
            query=query, limit=candidate_limit, source_filter=source_filter
        )

        chunk_lookup: dict[str, DocumentChunk] = {}
        vec_meta: dict[str, tuple[int, float]] = {}
        bm25_meta: dict[str, tuple[int, float]] = {}

        for rank, (chunk, score) in enumerate(vec_hits, start=1):
            chunk_lookup[chunk.chunk_id] = chunk
            vec_meta[chunk.chunk_id] = (rank, score)

        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            chunk_lookup[chunk.chunk_id] = chunk
            bm25_meta[chunk.chunk_id] = (rank, score)

        fused = reciprocal_rank_fusion(
            ranked_lists=[
                [chunk.chunk_id for chunk, _ in vec_hits],
                [chunk.chunk_id for chunk, _ in bm25_hits],
            ],
            k=self.rrf_k,
        )

        results: list[RetrievedChunk] = []
        for chunk_id, rrf_score in fused[:top_k]:
            chunk = chunk_lookup[chunk_id]
            v_rank, v_score = vec_meta.get(chunk_id, (None, None))
            b_rank, b_score = bm25_meta.get(chunk_id, (None, None))
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    score=rrf_score,
                    vector_rank=v_rank,
                    bm25_rank=b_rank,
                    vector_score=v_score,
                    bm25_score=b_score,
                )
            )
        return results

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._chunks_by_id)

    def list_sources(self) -> list[str]:
        """Return sorted unique source document names currently indexed."""
        return sorted({chunk.source for chunk in self._chunks_by_id.values()})

    def close(self) -> None:
        """Release underlying Qdrant client resources."""
        if self._owns_client:
            self.client.close()
