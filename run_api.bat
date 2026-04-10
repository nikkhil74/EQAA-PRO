@echo off
REM ================================================================
REM  EQAA Pro API Launcher -- FastAPI backend
REM ================================================================
set "DIR=%~dp0"
set "VENV=%DIR%venv\Scripts\python.exe"

if not exist "%VENV%" (
    echo [ERROR] venv not found.
    pause
    exit /b 1
)

echo Starting EQAA Pro API on http://localhost:8000 ...
"%VENV%" -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
pause
