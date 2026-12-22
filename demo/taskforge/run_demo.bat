@echo off
REM TaskForge demo launcher — runs the API on http://127.0.0.1:8765
REM Usage: run_demo.bat  (Ctrl+C to stop)
setlocal
cd /d "%~dp0"
set PYTHON=D:\Gemini\Project\KookAI\venv\Scripts\python.exe
if not exist "%PYTHON%" set PYTHON=python
"%PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port 8765
endlocal