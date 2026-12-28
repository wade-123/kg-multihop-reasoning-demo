@echo off
cd /d "%~dp0"
echo Starting KG Reasoning Lab ...
echo Open http://127.0.0.1:8765 in your browser.
start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8765"
python app.py
if errorlevel 1 (
  echo.
  echo Python failed. Install Python 3.10+ and try again.
  pause
)
