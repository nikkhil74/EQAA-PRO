@echo off
REM ================================================================
REM  EQAA Pro Launcher -- uses virtual environment Python
REM ================================================================
set "DIR=%~dp0"
set "VENV=%DIR%venv\Scripts\python.exe"

if not exist "%VENV%" (
    echo [ERROR] venv not found at %VENV%
    echo Create it:  python -m venv venv
    echo Install:    venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo Using: %VENV%
"%VENV%" --version

echo.
echo Starting EQAA Pro dashboard...
"%VENV%" -m streamlit run "%DIR%app.py" --server.headless true --server.port 8501
pause
