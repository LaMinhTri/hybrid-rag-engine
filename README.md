# Hybrid RAG & Document Search Engine (`hybrid-rag-engine`)

A clean, CPU-friendly Hybrid Retrieval-Augmented Generation (RAG) and document search service built with **FastAPI**, **Qdrant local persistent mode (`FastEmbed`)**, **BM25Okapi**, **Reciprocal Rank Fusion (RRF)**, and **Google Gemini (`google-genai`)**.

## Architecture

```text
PDFs (data/)
   │
   ▼  pypdf + boundary-aware overlapping chunking (src/ingest.py)
DocumentChunk[]  (deterministic UUIDv5 + source/page metadata)
   │
   ├──► Qdrant Local Disk (./qdrant_data) + FastEmbed (BAAI/bge-small-en)
   └──► In-memory BM25Okapi (auto-synced from Qdrant on startup)
            │
            ▼  Query -> Vector Top-N + BM25 Top-N -> Reciprocal Rank Fusion (src/retrieval.py)
        Ranked Chunks
            │
            ▼  google-genai (GEMINI_MODEL, default: gemini-3.8-flash) (src/generator.py)
    Grounded Answer + Inline Citations ([Source: file.pdf, Page N])
```

## Features

- **CPU-First Local Stack:** Uses `qdrant-client[fastembed]>=1.14.2` in persistent local disk mode (`QdrantClient(path="./qdrant_data")`) with ONNX-accelerated `BAAI/bge-small-en` embeddings via `models.Document(...)`, `upload_collection(...)`, and `query_points(...)`.
- **True Hybrid Retrieval:** Combines semantic dense retrieval (Qdrant) and exact lexical retrieval (`rank-bm25` `BM25Okapi`) using Reciprocal Rank Fusion (`k=60`).
- **Restart Persistence:** On startup, the in-memory BM25 index automatically hydrates from the persisted Qdrant collection so both lexical and vector search work immediately after restarts.
- **Grounded Generation with Citations:** Uses the modern `google-genai` SDK (`from google import genai`) with strict grounding instructions and structured `Citation` payloads.
- **Built-in Evaluation Harness:** Standalone script (`eval/evaluate.py`) benchmarks **Vector-only**, **BM25-only**, and **Hybrid (RRF)** on **Recall@5** and **MRR**.

## Directory Structure

```text
hybrid-rag-engine/
├── data/                    # Place input PDFs here
├── src/
│   ├── __init__.py
│   ├── config.py            # Environment & hyperparameter settings
│   ├── schemas.py           # Pydantic v2 request/response models
│   ├── ingest.py            # PDF extraction + overlapping text chunking + metadata
│   ├── retrieval.py         # HybridRetriever (BM25 + Qdrant FastEmbed + RRF)
│   ├── generator.py         # Gemini grounded answer generation with citations
│   └── main.py              # FastAPI app (/health, /ingest, /ingest/upload, /query)
├── eval/
│   ├── sample_questions.json # Template evaluation dataset (question + expected source/page)
│   └── evaluate.py          # Compares Vector-only vs BM25-only vs Hybrid (RRF) on Recall@5 & MRR
├── tests/
│   └── test_retrieval.py    # Pytest unit tests for chunking, RRF math, retriever, and API
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart (Local Python 3.11+)

### Option A: One-Click Launcher (Windows)
Double-click `start.bat` — it sets up `.venv` and `.env` if needed, launches the server, and opens the built-in Web UI at **`http://127.0.0.1:8000`** where you can drag-and-drop PDFs and ask questions directly.

### Option B: Manual CLI
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and set GEMINI_API_KEY

# 4. Run the FastAPI server
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **`http://localhost:8000`** for the built-in Web UI (drag-and-drop PDF upload, mode selector, document filter, and grounded citation cards), or **`http://localhost:8000/docs`** for OpenAPI/Swagger documentation.

## API Usage

### 1. Health Check
```bash
curl http://localhost:8000/health
```

### 2. Ingest PDFs from `data/`
Drop PDF files into `data/` and trigger ingestion:
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"recreate_collection": false}'
```

Or upload PDFs directly via multipart form data:
```bash
curl -X POST http://localhost:8000/ingest/upload \
  -F "files=@./path/to/manual.pdf"
```

### 3. Hybrid Query + Grounded Answer
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does error code ERR-4092-QX indicate?",
    "top_k": 5,
    "mode": "hybrid",
    "generate_answer": true
  }'
```

Set `"generate_answer": false` to run pure hybrid/vector/BM25 document retrieval without calling Gemini (works without a `GEMINI_API_KEY`).

## Testing & Evaluation

### Run Unit Tests
```bash
pytest -v
```

### Run Retrieval Benchmark (Recall@5 & MRR)
Run immediately against the built-in synthetic corpus matching `eval/sample_questions.json`:
```bash
python eval/evaluate.py --demo
```

Or benchmark against your own PDFs in `data/` and custom evaluation JSON:
```bash
python eval/evaluate.py --ingest-dir ./data --recreate --dataset eval/sample_questions.json --k 5
```

## Docker

```bash
# Build image
docker build -t hybrid-rag-engine .

# Run container with persistent local Qdrant storage and PDF data folder
docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/qdrant_data:/app/qdrant_data" \
  hybrid-rag-engine
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(unset)* | API key for `google-genai` answer generation |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model ID used by `AnswerGenerator` |
| `QDRANT_PATH` | `./qdrant_data` | Local disk directory for Qdrant persistence |
| `QDRANT_COLLECTION` | `hybrid_rag_chunks` | Qdrant collection name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en` | FastEmbed dense model name |
| `DATA_DIR` | `./data` | Default directory scanned by `/ingest` |
| `CHUNK_SIZE` | `800` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `160` | Overlapping characters between consecutive chunks |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `DEFAULT_TOP_K` | `5` | Default number of returned chunks |
| `CANDIDATE_MULTIPLIER` | `3` | Per-retriever candidate multiplier before RRF fusion |
| `GENERATION_TEMPERATURE` | `0.1` | Sampling temperature for grounded Gemini answers |
| `MAX_OUTPUT_TOKENS` | `1024` | Max output tokens for Gemini responses |
