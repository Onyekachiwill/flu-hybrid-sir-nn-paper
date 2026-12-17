"""Data access for the CDC FluSight forecast hub (2025-26 season).

All data are read from a local clone of
https://github.com/cdcepi/FluSight-forecast-hub
(set the FLUSIGHT_HUB environment variable; by default the filtered copy in
../data_snapshot is used, which reproduces the paper exactly).

* target-data/time-series.csv          : versioned ("as_of") NHSN admissions,
                                         used to build real-time training data.
* target-data/target-hospital-admissions.csv : latest NHSN admissions, used as
                                         ground truth for scoring.
* model-output/<model>/<date>-<model>.csv     : submitted quantile forecasts.
"""
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

HUB_DIR = os.environ.get(
    "FLUSIGHT_HUB", os.path.join(os.path.dirname(__file__), "..", "data_snapshot")
)
TARGET = "wk inc flu hosp"
QUANTILES = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                      0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
HORIZONS = [0, 1, 2, 3]


def season_reference_dates(start="2025-11-22", end="2026-05-23"):
    """Saturdays on which FluSight forecasts were referenced in 2025-26."""
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    out = []
    while d0 <= d1:
        out.append(d0.isoformat())
        d0 += timedelta(days=7)
    return out


def load_versioned():
    ts = pd.read_csv(os.path.join(HUB_DIR, "target-data", "time-series.csv"), dtype={"location": str})
    ts = ts[ts.target == TARGET].copy()
    return ts


def load_truth():
    th = pd.read_csv(os.path.join(HUB_DIR, "target-data", "target-hospital-admissions.csv"),
                     dtype={"location": str})
    return th.rename(columns={"date": "target_end_date"})[["target_end_date", "location", "location_name", "value"]]


def vintage_for(ref_date, versioned):
    """Data vintage released on the Wednesday before the reference Saturday.

    Returns None if that exact vintage is not archived (the week is then
    excluded for *all* models, so that comparisons stay on identical weeks).
    """
    as_of = (date.fromisoformat(ref_date) - timedelta(days=3)).isoformat()
    v = versioned[versioned.as_of == as_of]
    return (as_of, v) if len(v) else (as_of, None)


def training_matrix(vint, locations, last_obs, window):
    """Matrix Y[location, week] of the last `window` weeks ending at last_obs."""
    end = date.fromisoformat(last_obs)
    dates = [(end - timedelta(days=7 * (window - 1 - k))).isoformat() for k in range(window)]
    piv = vint.pivot_table(index="location", columns="target_end_date", values="observation")
    Y = piv.reindex(index=locations, columns=dates).to_numpy(dtype=float)
    return dates, Y


def load_model_forecasts(model, ref_dates):
    frames = []
    for r in ref_dates:
        f = os.path.join(HUB_DIR, "model-output", model, f"{r}-{model}.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, dtype={"location": str, "output_type_id": str})
        d = d[(d.target == TARGET) & (d.output_type == "quantile") & (d.horizon.isin(HORIZONS))].copy()
        d["quantile"] = d.output_type_id.astype(float)
        d["model"] = model
        frames.append(d[["model", "reference_date", "location", "horizon", "target_end_date", "quantile", "value"]])
    return pd.concat(frames, ignore_index=True)
