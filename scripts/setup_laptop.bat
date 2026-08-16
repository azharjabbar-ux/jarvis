@echo off
REM JARVIS — Laptop / desktop app setup (GUI + voice) for Windows
setlocal EnableExtensions
cd /d "%~dp0\.."

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found on PATH. Install Python 3.11+ from https://python.org
  exit /b 1
)

echo ==^> Using Python:
python --version

if not exist .venv (
  echo ==^> Creating virtualenv .venv
  python -m venv .venv
)

call .venv\Scripts\activate.bat
echo ==^> Upgrading pip
python -m pip install --upgrade pip >nul

echo ==^> Installing laptop desktop dependencies ^(GUI + voice^)
python -m pip install -r requirements-desktop.txt
if errorlevel 1 (
  echo pip install failed. On Windows, PyAudio may need a wheel — try:
  echo   pip install pipwin ^&^& pipwin install pyaudio
  exit /b 1
)

if not exist .env (
  if exist .env.example (
    copy /Y .env.example .env >nul
    echo ==^> Created .env from .env.example — add ANTHROPIC_API_KEY or OPENAI_API_KEY
  ) else if exist env.example (
    copy /Y env.example .env >nul
    echo ==^> Created .env from env.example — add ANTHROPIC_API_KEY or OPENAI_API_KEY
  )
) else (
  echo ==^> .env already present
)

echo ==^> Creating runtime data directories
mkdir data\logs 2>nul
mkdir data\audit_logs 2>nul
mkdir data\memory_store 2>nul
mkdir data\memory_backup 2>nul
mkdir data\vectordb 2>nul
mkdir data\temp 2>nul
mkdir data\outputs 2>nul
mkdir data\uploads 2>nul
mkdir data\creative\images 2>nul
mkdir data\finance 2>nul
mkdir data\speaker_profiles 2>nul

echo ==^> Environment check
python scripts\check_laptop_env.py

echo.
echo ==^> Optional Windows packages:
echo     winget install UB-Mannheim.TesseractOCR
echo     winget install Gyan.FFmpeg
echo.
echo ==^> JARVIS laptop environment ready.
echo     Activate:  .venv\Scripts\activate
echo     Run app:   scripts\start_jarvis.bat --mode full
echo     Or:        python main.py --mode full
endlocal
