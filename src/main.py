"""FastAPI service exposing /health, /ingest, /ingest/upload, and /query."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse

from src import __version__
from src.config import Settings, get_settings
from src.generator import AnswerGenerator, GeneratorConfigurationError
from src.ingest import ingest_directory, ingest_files
from src.retrieval import HybridRetriever
from src.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    generator: AnswerGenerator | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        owns_retriever = retriever is None
        active_retriever = retriever or HybridRetriever(
            qdrant_path=app_settings.qdrant_path,
            collection_name=app_settings.qdrant_collection,
            embedding_model=app_settings.embedding_model,
            rrf_k=app_settings.rrf_k,
            candidate_multiplier=app_settings.candidate_multiplier,
        )
        active_generator = generator or AnswerGenerator(
            model=app_settings.gemini_model,
            api_key=app_settings.gemini_api_key,
            temperature=app_settings.generation_temperature,
            max_output_tokens=app_settings.max_output_tokens,
        )

        fastapi_app.state.settings = app_settings
        fastapi_app.state.retriever = active_retriever
        fastapi_app.state.generator = active_generator

        logger.info(
            "Hybrid RAG Engine ready (collection=%s, indexed_chunks=%d, model=%s)",
            app_settings.qdrant_collection,
            active_retriever.count(),
            app_settings.gemini_model,
        )
        try:
            yield
        finally:
            if owns_retriever:
                active_retriever.close()

    fastapi_app = FastAPI(
        title="Hybrid RAG & Document Search Engine",
        description=(
            "CPU-friendly hybrid search engine combining BM25Okapi keyword retrieval, "
            "Qdrant local FastEmbed dense vectors (BAAI/bge-small-en), "
            "Reciprocal Rank Fusion (RRF), and Gemini grounded generation."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    ui_html_path = Path(__file__).resolve().parent / "static" / "index.html"

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_ui() -> HTMLResponse:
        return HTMLResponse(content=ui_html_path.read_text(encoding="utf-8"))

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        cfg: Settings = request.app.state.settings
        ret: HybridRetriever = request.app.state.retriever
        gen: AnswerGenerator = request.app.state.generator
        return HealthResponse(
            status="ok",
            qdrant_path=cfg.qdrant_path,
            collection_name=cfg.qdrant_collection,
            indexed_chunks=ret.count(),
            sources=ret.list_sources(),
            embedding_model=cfg.embedding_model,
            gemini_model=gen.model,
            gemini_configured=gen.is_configured,
        )

    @fastapi_app.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
    def ingest(
        request: Request,
        payload: IngestRequest | None = Body(default=None),
    ) -> IngestResponse:
        cfg: Settings = request.app.state.settings
        ret: HybridRetriever = request.app.state.retriever
        req = payload or IngestRequest()

        chunk_size = req.chunk_size if req.chunk_size is not None else cfg.chunk_size
        chunk_overlap = (
            req.chunk_overlap if req.chunk_overlap is not None else cfg.chunk_overlap
        )
        if chunk_overlap >= chunk_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"chunk_overlap ({chunk_overlap}) must be strictly smaller "
                    f"than chunk_size ({chunk_size})."
                ),
            )

        try:
            if req.file_paths:
                chunks, sources, pages_processed = ingest_files(
                    req.file_paths,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            else:
                target_dir = req.data_dir or cfg.data_dir
                chunks, sources, pages_processed = ingest_directory(
                    target_dir,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        indexed = ret.index_chunks(chunks, recreate=req.recreate_collection)
        return IngestResponse(
            files_processed=len(sources),
            pages_processed=pages_processed,
            chunks_indexed=indexed,
            total_indexed_chunks=ret.count(),
            sources=sources,
        )

    @fastapi_app.post(
        "/ingest/upload",
        response_model=IngestResponse,
        tags=["ingestion"],
    )
    async def ingest_upload(
        request: Request,
        files: list[UploadFile] = File(...),
        recreate_collection: bool = False,
    ) -> IngestResponse:
        """Upload one or more PDF files, save them to DATA_DIR, and index them."""
        cfg: Settings = request.app.state.settings
        ret: HybridRetriever = request.app.state.retriever

        data_path = Path(cfg.data_dir)
        data_path.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for upload in files:
            safe_name = Path(upload.filename or "").name
            if not safe_name.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Only PDF files are supported (got '{safe_name or 'unnamed'}').",
                )
            dest = data_path / safe_name
            content = await upload.read()
            dest.write_bytes(content)
            saved_paths.append(dest)

        chunks, sources, pages_processed = ingest_files(
            saved_paths,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        indexed = ret.index_chunks(chunks, recreate=recreate_collection)
        return IngestResponse(
            files_processed=len(sources),
            pages_processed=pages_processed,
            chunks_indexed=indexed,
            total_indexed_chunks=ret.count(),
            sources=sources,
        )

    @fastapi_app.post("/query", response_model=QueryResponse, tags=["search"])
    def query(request: Request, payload: QueryRequest) -> QueryResponse:
        ret: HybridRetriever = request.app.state.retriever
        gen: AnswerGenerator = request.app.state.generator

        started = time.perf_counter()
        results = ret.search(
            query=payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            source_filter=payload.source_filter,
        )

        answer: str | None = None
        citations = []

        if payload.generate_answer:
            try:
                answer, citations = gen.generate(query=payload.query, chunks=results)
            except GeneratorConfigurationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc
            except Exception as exc:
                logger.exception("Gemini generation failed")
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"LLM generation error: {exc}",
                ) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return QueryResponse(
            query=payload.query,
            mode=payload.mode,
            answer=answer,
            citations=citations,
            results=results,
            latency_ms=elapsed_ms,
        )

    return fastapi_app


app = create_app()
