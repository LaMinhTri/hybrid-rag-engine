# hybrid-rag-engine

Local CPU document search and RAG service built with FastAPI, Qdrant (`FastEmbed`), `rank-bm25`, and `google-genai`.

PDFs are extracted with `pypdf`, split into overlapping character chunks with deterministic UUIDv5 IDs, and indexed into both a local Qdrant disk store (`BAAI/bge-small-en` via ONNX) and an in-memory `BM25Okapi` index. Queries combine dense and lexical results using Reciprocal Rank Fusion (`k=60`) and optionally pass the top chunks to Gemini for cited answers.

## Local Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Set GEMINI_API_KEY in .env (optional if using generate_answer=false)

uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the lightweight web UI or `http://127.0.0.1:8000/docs` for Swagger. On Windows you can also run `start.bat`.

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Minimal browser UI for uploading PDFs and testing queries |
| `GET /health` | Indexed chunk count, loaded sources, and model status |
| `POST /ingest` | Parse and index all PDFs in `data/` (or explicit `file_paths`) |
| `POST /ingest/upload` | Upload PDF files via multipart form data and index them |
| `POST /query` | Search (`hybrid`, `vector`, `bm25`) with optional Gemini answer + citations |

Example query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Which Postgres error code indicates a deadlock?", "top_k": 5, "mode": "hybrid", "generate_answer": false}'
```

## Tests & Evaluation

```bash
# Unit & API tests (uses an offline Qdrant stub, no model download)
pytest -v

# Benchmark vector-only vs BM25-only vs hybrid RRF on the 20-page demo notes
python eval/evaluate.py --demo --k 5

# Benchmark against your own PDFs in data/
python eval/evaluate.py --ingest-dir ./data --recreate --dataset eval/sample_questions.json
```

Sample output from `python eval/evaluate.py --demo --k 3` on a laptop CPU (12 queries over 20 technical note pages):

```text
Mode           |   Recall@3 |        MRR |     Hits | Avg Latency (ms)
----------------------------------------------------------------------
Vector-only    |     1.0000 |     0.9167 |    12/12 |            13.45
BM25-only      |     0.7500 |     0.6528 |     9/12 |             0.40
Hybrid (RRF)   |     1.0000 |     0.8750 |    12/12 |            12.77
```

## Docker

```bash
docker build -t hybrid-rag-engine .
docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/qdrant_data:/app/qdrant_data" \
  hybrid-rag-engine
```

## Notes & Tradeoffs

- **Single-process local storage**: Local disk mode (`QdrantClient(path="./qdrant_data")`) acquires a file lock, so run a single Uvicorn worker. For multi-worker deployments, point `QdrantClient` at a standalone Qdrant server container instead.
- **BM25 persistence**: `BM25Okapi` lives in memory and is rebuilt on startup by scrolling payloads from Qdrant. That keeps startup simple for a few thousand chunks, though very large corpora would want Qdrant sparse vectors or an external inverted index.
- **Small-corpus BM25 edge case**: On 1–2 chunk corpora, standard Okapi IDF evaluates to `<= 0` even on exact matches (`log((N - df + 0.5)/(df + 0.5))`). `HybridRetriever.search_bm25` falls back to normalized term overlap when `len(corpus) <= 2` so uploading a single short PDF still returns keyword hits.
- **Eval observation**: On the tiny 20-page demo notes, Vector-only edges out unweighted RRF on MRR (0.92 vs 0.88) because several queries are conceptual paraphrases with little keyword overlap. Hybrid fusion helps most on larger PDFs with exact identifiers, error codes, or domain acronyms, and no cross-encoder reranker is included to keep CPU query latency around 15–25 ms.
- **Config**: Environment variables live in `.env.example` (`GEMINI_API_KEY`, `GEMINI_MODEL`, `QDRANT_PATH`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RRF_K`).
