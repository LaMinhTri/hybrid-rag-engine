"""Unit tests for chunking, RRF fusion, HybridRetriever, and API endpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import Settings
from src.generator import AnswerGenerator
from src.ingest import chunk_text, clean_text, make_chunk_id
from src.main import create_app
from src.retrieval import HybridRetriever, reciprocal_rank_fusion, tokenize
from src.schemas import Citation, DocumentChunk, RetrievalMode, RetrievedChunk


class TestChunking:
    def test_clean_text_repairs_hyphens_and_normalizes_whitespace(self) -> None:
        raw = "Hybrid re-\ntrieval   combines\r\n\r\n\r\nBM25\x00 and vectors.  "
        assert clean_text(raw) == "Hybrid retrieval combines\n\nBM25 and vectors."

    def test_chunk_text_empty_and_whitespace_returns_empty_list(self) -> None:
        assert chunk_text("") == []
        assert chunk_text("   \n\t  ") == []

    def test_chunk_text_short_text_returns_single_chunk(self) -> None:
        text = "Short single paragraph."
        assert chunk_text(text, chunk_size=100, chunk_overlap=20) == [text]

    def test_chunk_text_produces_overlapping_chunks(self) -> None:
        sentences = [f"Sentence number {i} contains factual data." for i in range(12)]
        chunks = chunk_text(" ".join(sentences), chunk_size=120, chunk_overlap=35)
        assert len(chunks) >= 3
        assert all(len(c) <= 120 for c in chunks)

        for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
            tail_words = prev_chunk.split()[-3:]
            assert any(word in next_chunk for word in tail_words)

    def test_chunk_text_unbroken_string_makes_strict_progress(self) -> None:
        chunks = chunk_text("a" * 250, chunk_size=100, chunk_overlap=25)
        assert len(chunks) >= 3
        assert chunks[0] == "a" * 100
        assert chunks[-1].endswith("a")

    @pytest.mark.parametrize(
        ("chunk_size", "chunk_overlap"),
        [(0, 0), (-10, 0), (100, -1), (100, 100), (100, 120)],
    )
    def test_chunk_text_invalid_bounds_raise_value_error(
        self, chunk_size: int, chunk_overlap: int
    ) -> None:
        with pytest.raises(ValueError):
            chunk_text("Some sample text", chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def test_make_chunk_id_is_deterministic_and_unique(self) -> None:
        assert make_chunk_id("guide.pdf", 2, 0) == make_chunk_id("guide.pdf", 2, 0)
        assert make_chunk_id("guide.pdf", 2, 0) != make_chunk_id("guide.pdf", 2, 1)


class TestRRF:
    def test_tokenize_extracts_lowercase_alphanumeric_terms(self) -> None:
        assert tokenize("SQLSTATE-40P01: CPU_Mode (v2.1)!") == [
            "sqlstate",
            "40p01",
            "cpu",
            "mode",
            "v2",
            "1",
        ]

    def test_rrf_exact_score_math(self) -> None:
        vector_ranks = ["doc_a", "doc_b", "doc_c"]
        bm25_ranks = ["doc_b", "doc_d", "doc_a"]
        fused = dict(reciprocal_rank_fusion([vector_ranks, bm25_ranks], k=60))

        assert fused["doc_b"] == pytest.approx(1 / 62 + 1 / 61)
        assert fused["doc_a"] == pytest.approx(1 / 61 + 1 / 63)
        assert fused["doc_d"] == pytest.approx(1 / 62)
        assert fused["doc_c"] == pytest.approx(1 / 63)

    def test_rrf_boosts_consensus_item_above_single_list_top_hit(self) -> None:
        fused = reciprocal_rank_fusion(
            [["doc_vec_only", "doc_shared"], ["doc_bm25_only", "doc_shared"]],
            k=60,
        )
        assert fused[0][0] == "doc_shared"
        assert fused[0][1] > fused[1][1]

    def test_rrf_deduplicates_repeated_ids_within_same_list(self) -> None:
        fused = dict(reciprocal_rank_fusion([["doc_a", "doc_a", "doc_b"]], k=60))
        assert fused["doc_a"] == pytest.approx(1 / 61)
        assert fused["doc_b"] == pytest.approx(1 / 62)

    def test_rrf_respects_custom_weights_and_tie_breaks_deterministically(self) -> None:
        tied = reciprocal_rank_fusion([["doc_z"], ["doc_a"]], k=60)
        assert [doc_id for doc_id, _ in tied] == ["doc_a", "doc_z"]

        weighted = reciprocal_rank_fusion([["doc_z"], ["doc_a"]], k=60, weights=[2.0, 1.0])
        assert weighted[0][0] == "doc_z"
        assert weighted[0][1] == pytest.approx(2.0 / 61)
        assert weighted[1][1] == pytest.approx(1.0 / 61)

    def test_rrf_handles_empty_inputs_and_validates_params(self) -> None:
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

        with pytest.raises(ValueError):
            reciprocal_rank_fusion([["a"]], k=0)
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
        with pytest.raises(ValueError):
            reciprocal_rank_fusion([["a"]], weights=[-0.5])


class _FakeQdrantClient:
    """In-memory stub so unit tests run offline without loading ONNX weights."""

    def __init__(self) -> None:
        self._collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._collections

    def get_embedding_size(self, model_name: str) -> int:
        return 384

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self._collections[collection_name] = {}

    def delete_collection(self, collection_name: str) -> None:
        self._collections.pop(collection_name, None)

    def upload_collection(
        self,
        collection_name: str,
        vectors: list[Any],
        payload: list[dict[str, Any]],
        ids: list[str],
        batch_size: int = 64,
    ) -> None:
        store = self._collections.setdefault(collection_name, {})
        for point_id, pl in zip(ids, payload):
            store[point_id] = pl

    def scroll(
        self,
        collection_name: str,
        limit: int = 256,
        offset: Any = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[Any], Any]:
        store = self._collections.get(collection_name, {})
        return [SimpleNamespace(id=pid, payload=pl) for pid, pl in store.items()], None

    def query_points(
        self,
        collection_name: str,
        query: Any,
        query_filter: Any = None,
        limit: int = 5,
        with_payload: bool = True,
    ) -> Any:
        q_tokens = set(tokenize(getattr(query, "text", str(query))))
        source_filter = None
        if query_filter and getattr(query_filter, "must", None):
            source_filter = query_filter.must[0].match.value

        scored = []
        for pid, pl in self._collections.get(collection_name, {}).items():
            if source_filter and pl.get("source") != source_filter:
                continue
            overlap = len(q_tokens & set(tokenize(pl["text"])))
            score = (overlap + 0.1) / (len(q_tokens) + 1.0)
            scored.append(SimpleNamespace(id=pid, score=score, payload=pl))

        scored.sort(key=lambda p: (-p.score, p.id))
        return SimpleNamespace(points=scored[:limit])

    def close(self) -> None:
        return None


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id=make_chunk_id("postgres_notes.pdf", 3, 0),
            text="SQLSTATE 40P01 is raised when two sessions wait on each other's row locks.",
            source="postgres_notes.pdf",
            page=3,
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id=make_chunk_id("fastapi_notes.pdf", 2, 0),
            text="FastAPI returns HTTP 422 Unprocessable Entity when Pydantic validation fails.",
            source="fastapi_notes.pdf",
            page=2,
            chunk_index=0,
        ),
        DocumentChunk(
            chunk_id=make_chunk_id("linux_networking.pdf", 2, 0),
            text="Closed TCP sockets remain in TIME_WAIT unless SO_REUSEADDR is enabled.",
            source="linux_networking.pdf",
            page=2,
            chunk_index=0,
        ),
    ]


class TestHybridRetrieverAndAPI:
    def test_hybrid_retriever_modes_and_source_filter(self) -> None:
        retriever = HybridRetriever(
            collection_name="test_chunks",
            client=_FakeQdrantClient(),  # type: ignore[arg-type]
        )
        assert retriever.index_chunks(_sample_chunks()) == 3
        assert retriever.count() == 3

        hybrid_hits = retriever.search("SQLSTATE 40P01 row locks", top_k=2, mode=RetrievalMode.HYBRID)
        assert hybrid_hits[0].source == "postgres_notes.pdf"
        assert hybrid_hits[0].vector_rank == 1
        assert hybrid_hits[0].bm25_rank == 1

        filtered = retriever.search(
            "Pydantic validation",
            top_k=3,
            mode=RetrievalMode.HYBRID,
            source_filter="fastapi_notes.pdf",
        )
        assert filtered and all(h.source == "fastapi_notes.pdf" for h in filtered)

    def test_bm25_handles_tiny_two_chunk_corpus(self) -> None:
        retriever = HybridRetriever(
            collection_name="tiny_chunks",
            client=_FakeQdrantClient(),  # type: ignore[arg-type]
        )
        retriever.index_chunks(_sample_chunks()[:2])
        hits = retriever.search("40P01", top_k=2, mode=RetrievalMode.BM25)
        assert len(hits) == 1
        assert hits[0].source == "postgres_notes.pdf"
        assert hits[0].bm25_rank == 1

    def test_fastapi_health_and_query_endpoints(self) -> None:
        retriever = HybridRetriever(
            collection_name="api_test_chunks",
            client=_FakeQdrantClient(),  # type: ignore[arg-type]
        )
        retriever.index_chunks(_sample_chunks())

        class _StubGenerator(AnswerGenerator):
            def __init__(self) -> None:
                super().__init__(model="gemini-3.8-flash", api_key="test-key")

            def generate(
                self, query: str, chunks: list[RetrievedChunk]  # type: ignore[override]
            ) -> tuple[str, list[Citation]]:
                top = chunks[0]
                return (
                    f"Answer for '{query}' [Source: {top.source}, Page {top.page}].",
                    [
                        Citation(
                            source=top.source,
                            page=top.page,
                            chunk_id=top.chunk_id,
                            snippet=top.text[:80],
                        )
                    ],
                )

        settings = Settings(
            gemini_api_key="test-key",
            gemini_model="gemini-3.8-flash",
            qdrant_path=":memory:",
            qdrant_collection="api_test_chunks",
        )
        app = create_app(settings=settings, retriever=retriever, generator=_StubGenerator())

        with TestClient(app) as client:
            ui_res = client.get("/")
            assert ui_res.status_code == 200
            assert "hybrid-rag-engine" in ui_res.text

            health_res = client.get("/health")
            assert health_res.status_code == 200
            body = health_res.json()
            assert body["status"] == "ok"
            assert body["indexed_chunks"] == 3
            assert body["sources"] == [
                "fastapi_notes.pdf",
                "linux_networking.pdf",
                "postgres_notes.pdf",
            ]

            query_res = client.post(
                "/query",
                json={
                    "query": "What is SQLSTATE 40P01?",
                    "top_k": 2,
                    "mode": "hybrid",
                    "generate_answer": True,
                },
            )
            assert query_res.status_code == 200
            q_body = query_res.json()
            assert q_body["results"][0]["source"] == "postgres_notes.pdf"
            assert "postgres_notes.pdf" in q_body["answer"]
            assert len(q_body["citations"]) == 1

            search_only = client.post(
                "/query",
                json={
                    "query": "HTTP 422 validation",
                    "top_k": 2,
                    "mode": "bm25",
                    "generate_answer": False,
                },
            )
            assert search_only.status_code == 200
            assert search_only.json()["answer"] is None
            assert search_only.json()["results"][0]["source"] == "fastapi_notes.pdf"
