@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
    echo [2/3] Installing dependencies...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)

if not exist ".env" (
    copy /Y .env.example .env >nul
    echo Created .env from .env.example (edit .env to add GEMINI_API_KEY for AI answers).
)

echo [3/3] Starting Hybrid RAG Engine at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
.venv\Scripts\uvicorn.exe src.main:app --host 127.0.0.1 --port 8000
