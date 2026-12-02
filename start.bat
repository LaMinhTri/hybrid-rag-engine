@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist ".env" copy /Y .env.example .env >nul

echo Starting server on http://127.0.0.1:8000 (Ctrl+C to stop)
".venv\Scripts\python.exe" -m uvicorn src.main:app --host 127.0.0.1 --port 8000
pause
