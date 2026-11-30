@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Make sure Python 3.11+ is installed.
        pause
        exit /b 1
    )
    echo [2/3] Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    copy /Y .env.example .env >nul
    echo Created .env from .env.example ^(edit .env to add GEMINI_API_KEY for AI answers^).
)

echo [3/3] Starting Hybrid RAG Engine...
echo Waiting for server to finish loading ^(first boot takes ~10-15 seconds^)...

REM Wait in the background until /health responds, then open the browser
start /b "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 90; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Milliseconds 500 }"

".venv\Scripts\python.exe" -m uvicorn src.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo.
    echo Server exited with an error.
    pause
)
