"""Choose the random-walk scale sigma on the PREVIOUS season (2024-25) only.

For each archived 2024-25 vintage in TUNE_ASOF the model is trained on the last
WINDOW weeks available in that vintage and forecasts 1-4 weeks beyond the last
observation (equivalent to FluSight horizons 0-3). Mean WIS against the latest
data is reported for each sigma in GRID; the minimiser is used, unchanged, for
the 2025-26 evaluation season.

Usage: python tune.py [--mechanistic]   -> ../results/tuning_<MODEL>.csv
"""
import argparse
import os
from datetime import date, timedelta

import pandas as pd

import data as D
import run_forecasts as R
from score import score_table

TUNE_ASOF = ["2024-11-30", "2024-12-14", "2024-12-28", "2025-01-11", "2025-01-25",
             "2025-02-08", "2025-02-22", "2025-03-08", "2025-03-22"]
GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanistic", action="store_true")
    a = ap.parse_args()
    name = "MechSIR" if a.mechanistic else "HybridUDE"
    versioned, truth = D.load_versioned(), D.load_truth()
    frames = []
    for as_of in TUNE_ASOF:
        vint = versioned[versioned.as_of == as_of]
        last_obs = vint.target_end_date.max()
        locs = sorted(vint.location.unique())
        dates, Y = D.training_matrix(vint, locs, last_obs, R.WINDOW)
        ref = (date.fromisoformat(last_obs) + timedelta(days=7)).isoformat()
        fut = [(date.fromisoformat(ref) + timedelta(days=7 * h)).isoformat() for h in D.HORIZONS]
        qs, _ = R.fit_forecast(Y, dates, fut, a.mechanistic, GRID, int(as_of.replace("-", "")))
        for s, q in qs.items():
            d = R.to_hub(q, locs, ref, fut)
            d["quantile"] = d.output_type_id.astype(float)
            d["model"] = f"sigma={s}"
            frames.append(d)
        print(as_of, "done", flush=True)
    sc = score_table(pd.concat(frames, ignore_index=True), truth)
    sc["sigma"] = sc.model.str.replace("sigma=", "").astype(float)
    tab = sc.groupby("sigma")[["wis", "cov50", "cov95"]].mean()
    os.makedirs(R.OUT, exist_ok=True)
    import model as M
    tag = "" if a.mechanistic else f"_{M.FEATURES}_lam{M.LAM_F:g}" + ("_shared" if M.SHARE_NN else "")
    tab.to_csv(f"{R.OUT}/tuning_{name}{tag}.csv")
    print(tab)
    print("selected sigma:", tab.wis.idxmin())
