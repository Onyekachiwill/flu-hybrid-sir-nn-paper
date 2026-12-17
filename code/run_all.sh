#!/bin/sh
# Exact sequence used for the paper. Requires FLUSIGHT_HUB (see README.md).
set -e
# --- model development on the 2024-25 season only ---
python tune.py --mechanistic
HYB_FEATURES=state    HYB_LAMF=0.01 python tune.py
HYB_FEATURES=state    HYB_LAMF=1    python tune.py
HYB_FEATURES=state    HYB_LAMF=10   python tune.py
HYB_FEATURES=state    HYB_LAMF=100  python tune.py
HYB_FEATURES=seasonal HYB_LAMF=0.01 python tune.py
HYB_SHARE=1 HYB_FEATURES=state HYB_LAMF=0.01 python tune.py
HYB_SHARE=1 HYB_FEATURES=state HYB_LAMF=1    python tune.py
# --- selected configuration (minimum 2024-25 WIS), evaluated once on 2025-26 ---
HYB_FEATURES=state HYB_LAMF=10 python run_forecasts.py --sigma 0.4
python run_forecasts.py --mechanistic --sigma 0.1
python score.py
python analysis.py
python figures.py
