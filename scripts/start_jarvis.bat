@echo off
REM JARVIS Startup Script — Windows (laptop app defaults to full GUI mode)
cd /d "%~dp0\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist .env echo Warning: .env missing. Run scripts\setup_laptop.bat
if "%~1"=="" (
  python main.py --mode full
) else (
  python main.py %*
)
