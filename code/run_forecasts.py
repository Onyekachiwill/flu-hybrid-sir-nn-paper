"""Real-time retrospective forecasting with the hybrid SIR-NN model.

For every reference date r (Saturday) of the 2025-26 FluSight season the model
is trained ONLY on the data vintage released on the preceding Wednesday
(as_of = r - 3 days), using the last WINDOW weeks of reported admissions (last
observed week ending r - 7). Forecasts are made for horizons h = 0..3
(target_end_date = r + 7h).

Usage:
  python run_forecasts.py --sigma S [--mechanistic] [--dates d1,d2,...]
Outputs:
  ../results/forecasts/<MODEL>/<ref_date>-<MODEL>.csv  (hubverse quantile format)
  ../results/fits/<MODEL>/<ref_date>.npz               (fitted curves, beta multipliers)
"""
import argparse
import os
import time
from datetime import date, timedelta

import jax
import numpy as np
import pandas as pd

import data as D
import model as M

WINDOW = 20      # training weeks
SEEDS = 8        # ensemble members (random restarts) per location
STEPS = 2000     # Adam iterations
N_PATHS = 50     # stochastic-closure paths per member
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def woy(d):
    return date.fromisoformat(d).timetuple().tm_yday / 7.0


def fit_forecast(Y, dates, fut, mechanistic, sigmas, seed):
    """Fit L locations x SEEDS members; return quantiles for each sigma.

    Returns dict sigma -> (L, H, Q) quantile array, and a dict of fit outputs.
    """
    L, T = Y.shape
    w_train = np.array([woy(d) for d in dates], dtype=np.float32)
    w_all = np.array([woy(d) for d in dates + fut], dtype=np.float32)
    Yb = np.repeat(Y, SEEDS, axis=0).astype(np.float32)
    keys = jax.random.split(jax.random.PRNGKey(seed), L * SEEDS)
    if M.SHARE_NN and not mechanistic:
        params, losses = M.fit_pooled(jax.random.split(jax.random.PRNGKey(seed), SEEDS),
                                      Y.astype(np.float32), w_train, steps=STEPS)
    else:
        params, losses = M.fit_batch(keys, Yb, w_train, mechanistic=mechanistic, steps=STEPS)
    mu0, F, Reff, phi = (np.asarray(a) for a in M.predict_batch(params, w_all, mechanistic=mechanistic))
    rng = np.random.default_rng(seed)
    fl = np.asarray(losses[-1]).reshape(L, SEEDS)
    n_obs = (~np.isnan(Y)).sum(1)
    W = np.stack([np.repeat(M.member_weights(fl[i], n_obs[i]), N_PATHS) / N_PATHS for i in range(L)])
    out = {}
    for s in sigmas:
        mu, ph = M.predict_paths(params, w_all, jax.random.PRNGKey(seed + 1), float(s), T,
                                 mechanistic=mechanistic, n_paths=N_PATHS)
        mu = np.asarray(mu)[:, :, T:].reshape(L, SEEDS * N_PATHS, -1)
        ph = np.repeat(np.asarray(ph).reshape(L, SEEDS), N_PATHS, axis=1)
        out[s] = np.stack([M.nb_quantiles(mu[i], ph[i], D.QUANTILES, weights=W[i], rng=rng) for i in range(L)])
    fit = dict(mu=mu0.reshape(L, SEEDS, -1), F=F.reshape(L, SEEDS, -1), Reff=Reff.reshape(L, SEEDS, -1),
               phi=phi.reshape(L, SEEDS),
               final_loss=fl, weights=W[:, ::N_PATHS] * N_PATHS)
    return out, fit


def to_hub(q, locs, ref_date, fut):
    rows = []
    for i, loc in enumerate(locs):
        for h in D.HORIZONS:
            for qi, qq in enumerate(D.QUANTILES):
                rows.append((ref_date, loc, h, D.TARGET, fut[h], "quantile", qq, float(q[i, h, qi])))
    return pd.DataFrame(rows, columns=["reference_date", "location", "horizon", "target", "target_end_date",
                                       "output_type", "output_type_id", "value"])


def run(ref_date, versioned, mechanistic, sigma, name):
    as_of, vint = D.vintage_for(ref_date, versioned)
    if vint is None:
        print(f"{ref_date}: vintage {as_of} not archived -> skipped", flush=True)
        return
    last_obs = (date.fromisoformat(ref_date) - timedelta(days=7)).isoformat()
    locs = sorted(vint.location.unique())
    dates, Y = D.training_matrix(vint, locs, last_obs, WINDOW)
    fut = [(date.fromisoformat(ref_date) + timedelta(days=7 * h)).isoformat() for h in D.HORIZONS]
    t0 = time.time()
    qs, fit = fit_forecast(Y, dates, fut, mechanistic, [sigma], int(ref_date.replace("-", "")))
    os.makedirs(f"{OUT}/forecasts/{name}", exist_ok=True)
    os.makedirs(f"{OUT}/fits/{name}", exist_ok=True)
    to_hub(qs[sigma], locs, ref_date, fut).to_csv(f"{OUT}/forecasts/{name}/{ref_date}-{name}.csv", index=False)
    np.savez_compressed(f"{OUT}/fits/{name}/{ref_date}.npz", locs=np.array(locs), dates=np.array(dates + fut),
                        Y=Y, **fit)
    print(f"{ref_date}: {name} {len(locs)}x{SEEDS} models in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanistic", action="store_true")
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--dates", default=None)
    a = ap.parse_args()
    name = "MechSIR" if a.mechanistic else "HybridUDE"
    versioned = D.load_versioned()
    refs = a.dates.split(",") if a.dates else D.season_reference_dates()
    for r in refs:
        run(r, versioned, a.mechanistic, a.sigma, name)
