"""Standalone evaluation script comparing Vector-only, BM25-only, and Hybrid (RRF).

Computes Recall@K (default K=5) and Mean Reciprocal Rank (MRR) over an evaluation
dataset of questions with expected source filenames and page numbers.

Usage:
    # Evaluate against your indexed ./qdrant_data collection
    python eval/evaluate.py --dataset eval/sample_questions.json

    # Ingest PDFs from ./data into a fresh evaluation index and benchmark
    python eval/evaluate.py --ingest-dir ./data --dataset eval/sample_questions.json

    # Run immediately with the built-in synthetic corpus matching sample_questions.json
    python eval/evaluate.py --demo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python eval/evaluate.py` from repo root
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
    """Load evaluation questions from a JSON file."""
    path = Path(dataset_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["questions"] if isinstance(raw, dict) else raw

    examples: list[EvalExample] = []
    for idx, item in enumerate(items, start=1):
        pages: list[int] = []
        if "expected_pages" in item and item["expected_pages"] is not None:
            pages = [int(p) for p in item["expected_pages"]]
        elif "expected_page" in item and item["expected_page"] is not None:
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
    """Return True if a retrieved chunk matches the expected source and page."""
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
    """Compute (recall@k, reciprocal_rank) for a single query."""
    top_results = results[:k]
    for rank, chunk in enumerate(top_results, start=1):
        if is_relevant(chunk, example):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def evaluate_retriever(
    retriever: HybridRetriever,
    examples: list[EvalExample],
    k: int = 5,
) -> tuple[list[ModeMetrics], dict[str, list[dict[str, Any]]]]:
    """Benchmark Vector-only, BM25-only, and Hybrid (RRF) on Recall@K and MRR."""
    modes = [
        RetrievalMode.VECTOR,
        RetrievalMode.BM25,
        RetrievalMode.HYBRID,
    ]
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
                    "top_sources": [
                        f"{r.source}:p{r.page}" for r in results[:k]
                    ],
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
    """Synthetic multi-document corpus matching eval/sample_questions.json."""
    demo_pages: list[tuple[str, int, str]] = [
        (
            "ops_runbook.pdf",
            1,
            "Incident Management Policy: Severity 1 production outages require an initial "
            "engineering acknowledgement within 15 minutes and continuous status updates "
            "every 30 minutes until full service restoration is verified.",
        ),
        (
            "ops_runbook.pdf",
            2,
            "Cluster Failover Diagnostics: Error code ERR-4092-QX indicates a split-brain "
            "quorum lease expiration on the standby replica. Operators must fence the "
            "stale node before promoting a new primary leader.",
        ),
        (
            "ops_runbook.pdf",
            3,
            "Routine Maintenance Checklist: Verify disk utilization remains below 75% "
            "on persistent storage volumes prior to triggering scheduled compaction jobs.",
        ),
        (
            "architecture_guide.pdf",
            1,
            "CPU Deployment Optimization: When serving semantic search on CPU-only hosts "
            "without hardware accelerators, use quantized ONNX FastEmbed models such as "
            "BAAI/bge-small-en with compact batch sizes (32-64) to keep RAM usage low.",
        ),
        (
            "architecture_guide.pdf",
            2,
            "Chunking Strategy: Splitting long PDF pages with overlapping sliding windows "
            "preserves sentences and factual continuity across chunk boundaries so answers "
            "spanning two paragraphs are not truncated during indexing.",
        ),
        (
            "architecture_guide.pdf",
            3,
            "Hybrid Ranking Fusion: Reciprocal Rank Fusion combines dense semantic rankings "
            "and lexical BM25 rankings using score = sum(1 / (k + rank)). A smoothing "
            "constant of k=60 is recommended to balance top hits without over-penalizing "
            "slightly lower ranks.",
        ),
        (
            "security_policy.pdf",
            1,
            "Transport Security: All internal microservice APIs must enforce TLS 1.3 and "
            "short-lived bearer tokens issued by the central identity provider.",
        ),
        (
            "security_policy.pdf",
            2,
            "Snapshot Encryption Rotation: To rotate the Qdrant snapshot encryption key "
            "KMS-KEY-77B, provision a new envelope key version, re-encrypt active archives "
            "in dual-read mode, verify checksums, and revoke the retired version after 24h.",
        ),
    ]

    return [
        DocumentChunk(
            chunk_id=make_chunk_id(source, page, 0),
            text=text,
            source=source,
            page=page,
            chunk_index=0,
            total_pages=3,
        )
        for source, page, text in demo_pages
    ]


def print_summary_table(summaries: list[ModeMetrics], k: int) -> None:
    """Render a readable comparison table to stdout."""
    header = (
        f"{'Mode':<14} | {f'Recall@{k}':>10} | {'MRR':>10} | "
        f"{'Hits':>8} | {'Avg Latency (ms)':>16}"
    )
    divider = "-" * len(header)
    print("\nHybrid RAG Retrieval Evaluation Results")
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
        description="Compare Vector-only vs BM25-only vs Hybrid (RRF) on Recall@K and MRR."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_PROJECT_ROOT / "eval" / "sample_questions.json",
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Cutoff K for Recall@K and MRR (default: 5).",
    )
    parser.add_argument(
        "--qdrant-path",
        type=str,
        default=None,
        help="Qdrant persistent path (defaults to QDRANT_PATH from config).",
    )
    parser.add_argument(
        "--ingest-dir",
        type=Path,
        default=None,
        help="Optional PDF directory to ingest into the collection before evaluation.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the collection when used with --ingest-dir.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run against a built-in in-memory synthetic corpus matching sample_questions.json.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to export full evaluation results as JSON.",
    )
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
                "No chunks are indexed. Place PDFs in data/ and run with "
                "--ingest-dir ./data, or pass --demo to test with the synthetic corpus.",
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
            print(f"\nSaved detailed evaluation report to {args.output_json}")
        return 0
    finally:
        retriever.close()


if __name__ == "__main__":
    raise SystemExit(main())
