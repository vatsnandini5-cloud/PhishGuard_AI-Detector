@echo off
REM One-click setup + run for Windows. Double-click this file or run it in a terminal.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.10+ from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate.bat

echo Installing packages (first run takes a few minutes)...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )

if not exist model\phishing_model.joblib (
  echo Training the model...
  python train.py
  if errorlevel 1 ( pause & exit /b 1 )
)

start "" http://127.0.0.1:5000
python app.py
pause
