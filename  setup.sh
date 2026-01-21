#!/usr/bin/env bash
set -e

# 1) create venv if not exists
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

# 2) activate venv
source .venv/bin/activate

# 3) upgrade pip tools
python -m pip install --upgrade pip setuptools wheel

# 4) install requirements
python -m pip install -r requirements.txt

echo ""
echo "Setup complete."
echo "Next:"
echo "  source .venv/bin/activate"
echo "  python train_and_export.py"
echo "  streamlit run app.py"