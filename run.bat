@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo          LinguaMate AI - Launcher
echo ============================================

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher was not found. Install Python 3.10 or newer first.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3 -m venv .venv
  if errorlevel 1 goto :error
)

call ".venv\Scripts\activate.bat"
echo Installing or checking Python packages...
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :error

echo.
echo Make sure Ollama is running and qwen2.5-coder:7b is installed.
echo If needed, run: ollama pull qwen2.5-coder:7b
echo.
python -m streamlit run app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo An error occurred. Check the message above.
pause
exit /b 1
