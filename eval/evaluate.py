"""Compare Vector-only, BM25-only, and Hybrid (RRF) on Recall@K and MRR."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import get_settings
from src.ingest import ingest_directory, make_chunk_id
from src.retrieval import HybridRetriever
from src.schemas import DocumentChunk, RetrievalMode, RetrievedChunk


@dataclass
class EvalExample:
    id: str
    question: str
    expected_source: str
    expected_pages: list[int]


@dataclass
class ModeMetrics:
    mode: str
    recall_at_k: float
    mrr: float
    avg_latency_ms: float
    hits: int
    total: int


def load_dataset(dataset_path: str | Path) -> list[EvalExample]:
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    items = raw["questions"] if isinstance(raw, dict) else raw

    examples: list[EvalExample] = []
    for idx, item in enumerate(items, start=1):
        pages: list[int] = []
        if item.get("expected_pages") is not None:
            pages = [int(p) for p in item["expected_pages"]]
        elif item.get("expected_page") is not None:
            pages = [int(item["expected_page"])]

        examples.append(
            EvalExample(
                id=str(item.get("id", f"q{idx}")),
                question=str(item["question"]),
                expected_source=str(item["expected_source"]),
                expected_pages=pages,
            )
        )
    return examples


def is_relevant(chunk: RetrievedChunk, example: EvalExample) -> bool:
    if chunk.source.lower() != example.expected_source.lower():
        return False
    if example.expected_pages and chunk.page not in example.expected_pages:
        return False
    return True


def compute_query_metrics(
    results: list[RetrievedChunk],
    example: EvalExample,
    k: int,
) -> tuple[float, float]:
    for rank, chunk in enumerate(results[:k], start=1):
        if is_relevant(chunk, example):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def evaluate_retriever(
    retriever: HybridRetriever,
    examples: list[EvalExample],
    k: int = 5,
) -> tuple[list[ModeMetrics], dict[str, list[dict[str, Any]]]]:
    modes = [RetrievalMode.VECTOR, RetrievalMode.BM25, RetrievalMode.HYBRID]
    summaries: list[ModeMetrics] = []
    details: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        total_recall = 0.0
        total_rr = 0.0
        total_latency_ms = 0.0
        mode_details: list[dict[str, Any]] = []

        for ex in examples:
            started = time.perf_counter()
            results = retriever.search(query=ex.question, top_k=k, mode=mode)
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            recall, rr = compute_query_metrics(results, ex, k=k)
            total_recall += recall
            total_rr += rr
            total_latency_ms += elapsed_ms

            mode_details.append(
                {
                    "id": ex.id,
                    "question": ex.question,
                    "expected_source": ex.expected_source,
                    "expected_pages": ex.expected_pages,
                    f"recall_at_{k}": recall,
                    "reciprocal_rank": round(rr, 4),
                    "latency_ms": round(elapsed_ms, 2),
                    "top_sources": [f"{r.source}:p{r.page}" for r in results[:k]],
                }
            )

        n = max(len(examples), 1)
        summaries.append(
            ModeMetrics(
                mode=mode.value,
                recall_at_k=total_recall / n,
                mrr=total_rr / n,
                avg_latency_ms=total_latency_ms / n,
                hits=int(total_recall),
                total=len(examples),
            )
        )
        details[mode.value] = mode_details

    return summaries, details


def build_demo_chunks() -> list[DocumentChunk]:
    """Small technical notes corpus with distractors for local benchmarking."""
    demo_pages: list[tuple[str, int, str]] = [
        # postgres_notes.pdf
        (
            "postgres_notes.pdf",
            1,
            "PostgreSQL B-tree indexes speed up equality and range lookups. Composite "
            "indexes follow the leftmost-prefix rule, so column order should match the "
            "most selective WHERE filters.",
        ),
        (
            "postgres_notes.pdf",
            2,
            "MVCC keeps older tuple versions around for active snapshots. Updating or "
            "removing a tuple marks it dead rather than freeing bytes immediately; "
            "autovacuum later reclaims space for reuse while VACUUM FULL rewrites the table.",
        ),
        (
            "postgres_notes.pdf",
            3,
            "Lock Contention Reference: SQLSTATE 40P01 is raised when two sessions wait "
            "on each other's row locks in a cycle. Acquire locks in a consistent key order "
            "and retry aborted transactions at the application layer.",
        ),
        (
            "postgres_notes.pdf",
            4,
            "Queue Pattern: SELECT ... FOR UPDATE SKIP LOCKED lets multiple consumers "
            "claim pending tasks concurrently without blocking each other or processing "
            "the same item twice.",
        ),
        (
            "postgres_notes.pdf",
            5,
            "Monitoring Views: pg_stat_activity shows currently running backends and "
            "their active query text, whereas pg_stat_statements aggregates cumulative "
            "call counts, mean execution time, and shared block hits across restarts.",
        ),
        (
            "postgres_notes.pdf",
            6,
            "Query Plans: Plain EXPLAIN estimates costs without running the statement. "
            "Adding (ANALYZE, BUFFERS) executes the query and reports actual row counts, "
            "timing per node, and shared buffer hits versus disk reads.",
        ),
        (
            "postgres_notes.pdf",
            7,
            "Constraint Violations: SQLSTATE 23505 signals a unique_violation when two "
            "rows collide on a primary or unique key. Use INSERT ... ON CONFLICT DO UPDATE "
            "or deduplicate the incoming batch before writing.",
        ),
        (
            "postgres_notes.pdf",
            8,
            "Write-Ahead Logging: Setting wal_level=logical enables logical decoding for "
            "change data capture and logical replication slots, at the cost of extra WAL volume.",
        ),
        (
            "postgres_notes.pdf",
            9,
            "Connection Pooling: Spawning hundreds of direct Postgres backends wastes RAM "
            "and hurts lock throughput. Place PgBouncer or an application-side pool like "
            "psycopg_pool in front of the database.",
        ),
        (
            "postgres_notes.pdf",
            10,
            "Bulk Loading: COPY FROM STDIN bypasses per-row SQL parsing overhead and is "
            "usually an order of magnitude faster than executemany for staging large CSV batches.",
        ),
        # linux_networking.pdf
        (
            "linux_networking.pdf",
            1,
            "TCP Three-Way Handshake: Clients send SYN, servers reply SYN-ACK, and the "
            "client finishes with ACK. The listen backlog (somaxconn) caps how many "
            "completed connections can wait before accept() drains them.",
        ),
        (
            "linux_networking.pdf",
            2,
            "Socket Reuse: Closed TCP endpoints linger in TIME_WAIT for 2*MSL to absorb "
            "delayed packets. Setting SO_REUSEADDR allows a restarted daemon to bind the "
            "address again without waiting for TIME_WAIT sockets to expire.",
        ),
        (
            "linux_networking.pdf",
            3,
            "Inspecting Listening Ports: Running ss -tulpn lists active TCP (-t) and "
            "UDP (-u) listening sockets (-l) with owning process IDs (-p) and numeric "
            "ports (-n) instead of reverse DNS lookups.",
        ),
        (
            "linux_networking.pdf",
            4,
            "Descriptor Limits: Each open TCP connection and file handle consumes one "
            "descriptor from the per-process RLIMIT_NOFILE quota. Raise LimitNOFILE in "
            "systemd unit files and always close sockets in finally blocks.",
        ),
        (
            "linux_networking.pdf",
            5,
            "Keep-Alive Probes: TCP keepalive sends idle probes to detect dead peers "
            "behind stateful NAT gateways that silently drop long-lived idle connections.",
        ),
        # fastapi_notes.pdf
        (
            "fastapi_notes.pdf",
            1,
            "Concurrency Model: FastAPI runs plain def path functions in an AnyIO worker "
            "threadpool, whereas async def runs directly on the event loop. Use def for "
            "blocking I/O libraries (like sync database drivers) so the loop never stalls.",
        ),
        (
            "fastapi_notes.pdf",
            2,
            "Request Validation: When incoming JSON fails Pydantic schema checks, FastAPI "
            "rejects the request automatically with HTTP 422 Unprocessable Entity and a "
            "list of field-level error locations.",
        ),
        (
            "fastapi_notes.pdf",
            3,
            "Startup & Teardown: Pass an asynccontextmanager to FastAPI(lifespan=...) to "
            "initialize connection pools or ML models before traffic arrives and close them "
            "cleanly after the yield when the process terminates.",
        ),
        (
            "fastapi_notes.pdf",
            4,
            "Dependency Injection: Depends() lets routes share auth checks, DB sessions, "
            "and pagination parameters cleanly, and makes overriding them in TestClient easy.",
        ),
        (
            "fastapi_notes.pdf",
            5,
            "CORS Middleware: Browser clients calling an API on a different origin require "
            "CORSMiddleware with explicit allow_origins rather than wildcard credentials.",
        ),
    ]

    return [
        DocumentChunk(
            chunk_id=make_chunk_id(source, page, 0),
            text=text,
            source=source,
            page=page,
            chunk_index=0,
        )
        for source, page, text in demo_pages
    ]


def print_summary_table(summaries: list[ModeMetrics], k: int) -> None:
    header = (
        f"{'Mode':<14} | {f'Recall@{k}':>10} | {'MRR':>10} | "
        f"{'Hits':>8} | {'Avg Latency (ms)':>16}"
    )
    divider = "-" * len(header)
    print("\nRetrieval Evaluation Results")
    print(divider)
    print(header)
    print(divider)
    for row in summaries:
        label = {
            "vector": "Vector-only",
            "bm25": "BM25-only",
            "hybrid": "Hybrid (RRF)",
        }.get(row.mode, row.mode)
        print(
            f"{label:<14} | {row.recall_at_k:>10.4f} | {row.mrr:>10.4f} | "
            f"{f'{row.hits}/{row.total}':>8} | {row.avg_latency_ms:>16.2f}"
        )
    print(divider)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Vector-only, BM25-only, and Hybrid (RRF) on Recall@K and MRR."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_PROJECT_ROOT / "eval" / "sample_questions.json",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--qdrant-path", type=str, default=None)
    parser.add_argument("--ingest-dir", type=Path, default=None)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run against the built-in 20-page technical notes corpus.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    examples = load_dataset(args.dataset)
    if not examples:
        print("Evaluation dataset is empty.", file=sys.stderr)
        return 1

    if args.demo:
        retriever = HybridRetriever(
            qdrant_path=":memory:",
            collection_name="eval_demo_collection",
            embedding_model=settings.embedding_model,
            rrf_k=settings.rrf_k,
            candidate_multiplier=settings.candidate_multiplier,
        )
        retriever.index_chunks(build_demo_chunks(), recreate=True)
    else:
        qdrant_path = args.qdrant_path or settings.qdrant_path
        retriever = HybridRetriever(
            qdrant_path=qdrant_path,
            collection_name=settings.qdrant_collection,
            embedding_model=settings.embedding_model,
            rrf_k=settings.rrf_k,
            candidate_multiplier=settings.candidate_multiplier,
        )
        if args.ingest_dir is not None:
            chunks, sources, _ = ingest_directory(
                args.ingest_dir,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            retriever.index_chunks(chunks, recreate=args.recreate)
            print(f"Ingested {len(chunks)} chunks from {len(sources)} PDF(s).")

    try:
        if retriever.count() == 0:
            print(
                "No chunks indexed. Run with --ingest-dir ./data or --demo.",
                file=sys.stderr,
            )
            return 1

        summaries, details = evaluate_retriever(retriever, examples, k=args.k)
        print_summary_table(summaries, k=args.k)

        if args.output_json:
            payload = {
                "dataset": str(args.dataset),
                "k": args.k,
                "indexed_chunks": retriever.count(),
                "summaries": [asdict(s) for s in summaries],
                "details": details,
            }
            args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved detailed report to {args.output_json}")
        return 0
    finally:
        retriever.close()


if __name__ == "__main__":
    raise SystemExit(main())
