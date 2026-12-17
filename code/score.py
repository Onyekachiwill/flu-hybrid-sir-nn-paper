"""Scoring: weighted interval score (WIS), interval coverage, absolute error.

WIS follows Bracher et al. (2021), PLOS Comput Biol 17(2):e1008618, computed
in its equivalent quantile (pinball) loss form:
    WIS = (1/(K+1/2)) * sum_tau [ 1{y<=q_tau} - tau ] (q_tau - y)
over the 23 FluSight quantile levels (K = 11 central intervals + median).
Check: a point forecast (all quantiles equal to m) gives WIS = |y - m|.
"""
import os
import sys

import numpy as np
import pandas as pd

import data as D

RES = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = ["HybridUDE", "MechSIR", "FluSight-ensemble", "FluSight-baseline"]


def load_own(name, refs):
    fr = []
    for r in refs:
        f = f"{RES}/forecasts/{name}/{r}-{name}.csv"
        if os.path.exists(f):
            d = pd.read_csv(f, dtype={"location": str})
            d["quantile"] = d.output_type_id.astype(float)
            d["model"] = name
            fr.append(d[["model", "reference_date", "location", "horizon", "target_end_date", "quantile", "value"]])
    return pd.concat(fr, ignore_index=True)


def score_table(fc, truth):
    fc = fc.merge(truth[["target_end_date", "location", "value"]].rename(columns={"value": "truth"}),
                  on=["target_end_date", "location"], how="inner")
    tau, q, y = fc["quantile"].to_numpy(), fc["value"].to_numpy(), fc["truth"].to_numpy()
    fc["ql"] = ((y <= q).astype(float) - tau) * (q - y)
    key = ["model", "reference_date", "location", "horizon", "target_end_date"]
    g = fc.groupby(key)
    out = g.ql.sum().rename("wis").to_frame() / 11.5
    out["truth"] = g.truth.first()
    piv = fc.pivot_table(index=key, columns="quantile", values="value")
    out["median"] = piv[0.5]
    out["ae"] = (out["median"] - out["truth"]).abs()
    out["cov50"] = ((piv[0.25] <= out.truth) & (out.truth <= piv[0.75])).astype(float)
    out["cov95"] = ((piv[0.025] <= out.truth) & (out.truth <= piv[0.975])).astype(float)
    return out.reset_index()


def main():
    refs = D.season_reference_dates()
    versioned = D.load_versioned()
    eval_refs = [r for r in refs if D.vintage_for(r, versioned)[1] is not None]
    truth = D.load_truth()
    fc = [load_own(m, eval_refs) for m in MODELS[:2] if os.path.isdir(f"{RES}/forecasts/{m}")]
    fc += [D.load_model_forecasts(m, eval_refs) for m in MODELS[2:]]
    fc = pd.concat(fc, ignore_index=True)
    sc = score_table(fc, truth)
    # common set: forecasts present for every model
    key = ["reference_date", "location", "horizon"]
    n = sc.groupby(key).model.nunique()
    common = n[n == sc.model.nunique()].index
    sc = sc.set_index(key).loc[common].reset_index()
    sc.to_csv(f"{RES}/scores.csv", index=False)
    print("evaluation reference dates:", len(sc.reference_date.unique()), "of", len(refs))
    print("excluded:", sorted(set(refs) - set(eval_refs)))
    return sc


if __name__ == "__main__":
    sc = main()
    print(sc.groupby("model")[["wis", "ae", "cov50", "cov95"]].mean())
