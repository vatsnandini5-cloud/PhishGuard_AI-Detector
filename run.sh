#!/usr/bin/env bash
# One-command setup + run for macOS / Linux:   bash run.sh
set -e
cd "$(dirname "$0")"

PY=python3
command -v $PY >/dev/null 2>&1 || PY=python
command -v $PY >/dev/null 2>&1 || { echo "Python 3.10+ is required: https://www.python.org/downloads/"; exit 1; }

if [ ! -d venv ]; then
  echo "Creating virtual environment..."
  $PY -m venv venv
fi
source venv/bin/activate

echo "Installing packages (first run takes a few minutes)..."
python -m pip install --upgrade pip >/dev/null
pip install -r requirements.txt

if [ ! -f model/phishing_model.joblib ]; then
  echo "Training the model..."
  python train.py
fi

( sleep 2; (command -v open >/dev/null && open http://127.0.0.1:5000) || (command -v xdg-open >/dev/null && xdg-open http://127.0.0.1:5000) || true ) &
python app.py
