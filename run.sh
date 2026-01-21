#!/usr/bin/env bash
set -e

source .venv/bin/activate

# train + export artifacts (if needed)
python train_and_export.py

# run streamlit
streamlit run app.py