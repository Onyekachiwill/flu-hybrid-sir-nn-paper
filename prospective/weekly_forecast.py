"""Weekly prospective FluSight submission with the FROZEN hybrid SIR-NN model.

Frozen configuration (identical to the retrospective paper; do not change mid-season):
  network inputs = state + seasonal phase, lambda_f = 10, sigma = 0.4,
  training window = 20 weeks, 8 restarts, 2000 Adam steps, 50 closure paths.

Run every Wednesday after CDC's data release, e.g.
  HYB_FEATURES=state HYB_LAMF=10 python weekly_forecast.py --hub /path/to/FluSight-forecast-hub \
      --model-id DSU-HybridUDE --reference-date 2026-12-19

Training data: target-data/target-hospital-admissions.csv as released that Wednesday
(last observed week = reference_date - 7 days).
Output: model-output/<model-id>/<reference_date>-<model-id>.csv
  target 'wk inc flu hosp', horizons 0-3, 23 quantiles, integer values, all 53 locations.
"""
import argparse
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import data as D            # noqa: E402
import model as M           # noqa: E402
import run_forecasts as R   # noqa: E402

FROZEN = {"FEATURES": "state", "LAM_F": 10.0, "SIGMA": 0.4, "WINDOW": 20, "SEEDS": 8, "STEPS": 2000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--reference-date", required=True, help="Saturday after the Wednesday due date")
    ap.add_argument("--out", default=None, help="output root (default: <hub>/model-output)")
    a = ap.parse_args()

    assert M.FEATURES == FROZEN["FEATURES"] and M.LAM_F == FROZEN["LAM_F"], \
        "set HYB_FEATURES=state HYB_LAMF=10 (frozen configuration)"
    assert (R.WINDOW, R.SEEDS, R.STEPS) == (FROZEN["WINDOW"], FROZEN["SEEDS"], FROZEN["STEPS"])
    ref = date.fromisoformat(a.reference_date)
    assert ref.weekday() == 5, "reference date must be a Saturday"

    th = pd.read_csv(os.path.join(a.hub, "target-data", "target-hospital-admissions.csv"), dtype={"location": str})
    last_obs = (ref - timedelta(days=7)).isoformat()
    if th.date.max() != last_obs:
        sys.exit(f"latest data week is {th.date.max()}, expected {last_obs}: wait for the Wednesday release")
    locs = sorted(th.location.unique())
    vint = th.rename(columns={"date": "target_end_date", "value": "observation"})
    dates, Y = D.training_matrix(vint, locs, last_obs, R.WINDOW)
    fut = [(ref + timedelta(days=7 * h)).isoformat() for h in D.HORIZONS]

    qs, fit = R.fit_forecast(Y, dates, fut, False, [FROZEN["SIGMA"]], int(a.reference_date.replace("-", "")))
    q = qs[FROZEN["SIGMA"]]
    q = np.maximum.accumulate(np.round(q), axis=-1)          # integers, non-decreasing in tau
    df = R.to_hub(q, locs, a.reference_date, fut)
    df["output_type_id"] = df["output_type_id"].map(lambda x: f"{x:g}")
    df["value"] = df["value"].astype(int)

    out_dir = os.path.join(a.out or os.path.join(a.hub, "model-output"), a.model_id)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{a.reference_date}-{a.model_id}.csv")
    df.to_csv(path, index=False)
    np.savez_compressed(path.replace(".csv", "_fit.npz"), locs=np.array(locs), dates=np.array(dates + fut), Y=Y, **fit)
    print("wrote", path, len(df), "rows")


if __name__ == "__main__":
    main()
