"""Summary statistics, bootstrap intervals and LaTeX tables for the paper.

Reads ../results/scores.csv (written by score.py) and writes
../results/summary.json and ../outputs/tables/*.tex
"""
import json
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAB = os.path.join(os.path.dirname(__file__), "..", "outputs", "tables")
LABEL = {"HybridUDE": "Hybrid SIR--NN (ours)", "MechSIR": "Mechanistic SIR (ablation)",
         "FluSight-ensemble": "FluSight-ensemble", "FluSight-baseline": "FluSight-baseline"}
ORDER = ["HybridUDE", "MechSIR", "FluSight-ensemble", "FluSight-baseline"]
B = 2000


def add_phase(sc):
    """Phase of each target week relative to the location's 2025-26 peak (latest data)."""
    peak = (sc.drop_duplicates(["location", "target_end_date"])
              .sort_values("truth").groupby("location").tail(1)
              .set_index("location").target_end_date)
    d = (pd.to_datetime(sc.target_end_date) - pd.to_datetime(sc.location.map(peak))).dt.days
    sc["phase"] = np.where(d < -14, "growth", np.where(d > 14, "decline", "peak"))
    return sc


def boot_ratio(sc, a, b, rng, subset=None):
    """Ratio of mean WIS (a / b) with a 95% bootstrap CI resampling reference dates."""
    s = sc if subset is None else sc[subset]
    piv = s.pivot_table(index=["reference_date", "location", "horizon"], columns="model", values="wis")
    by_date = piv.groupby(level=0)[[a, b]].sum()
    n = by_date.groupby(level=0).size()
    point = by_date[a].sum() / by_date[b].sum()
    idx = rng.integers(0, len(by_date), size=(B, len(by_date)))
    A, Bv = by_date[a].to_numpy(), by_date[b].to_numpy()
    r = A[idx].sum(1) / Bv[idx].sum(1)
    return point, np.quantile(r, 0.025), np.quantile(r, 0.975)


def main():
    os.makedirs(TAB, exist_ok=True)
    sc = add_phase(pd.read_csv(f"{RES}/scores.csv", dtype={"location": str}))
    rng = np.random.default_rng(2026)
    out = {"n_reference_dates": int(sc.reference_date.nunique()),
           "n_locations": int(sc.location.nunique()),
           "n_forecasts_per_model": int(len(sc) / sc.model.nunique())}

    # ---- Table 1: overall
    g = sc.groupby("model")
    overall = pd.DataFrame({"wis": g.wis.mean(), "ae": g.ae.mean(), "cov50": g.cov50.mean(), "cov95": g.cov95.mean()})
    base = overall.loc["FluSight-baseline", "wis"]
    overall["rel"] = overall.wis / base
    us = sc[sc.location == "US"].groupby("model").wis.mean()
    st = sc[sc.location != "US"].groupby("model").wis.mean()
    overall["wis_us"], overall["wis_states"] = us, st
    out["overall"] = overall.round(4).to_dict(orient="index")
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Model & Mean WIS & Rel.\ WIS & MAE & 50\% cov. & 95\% cov. & WIS (US) & WIS (52 juris.) \\", r"\midrule"]
    for m in ORDER:
        o = overall.loc[m]
        lines.append(f"{LABEL[m]} & {o.wis:.1f} & {o.rel:.3f} & {o.ae:.1f} & {o.cov50:.3f} & {o.cov95:.3f} & {o.wis_us:,.0f} & {o.wis_states:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{TAB}/overall.tex", "w").write("\n".join(lines))

    # ---- Table 2: bootstrap ratios
    comps = [("HybridUDE", "FluSight-baseline"), ("HybridUDE", "FluSight-ensemble"), ("HybridUDE", "MechSIR"),
             ("FluSight-ensemble", "FluSight-baseline"), ("MechSIR", "FluSight-baseline")]
    out["ratios"] = {}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Comparison (A / B) & All weeks & Growth & Peak ($\pm$2 wk) & Decline \\", r"\midrule"]
    for a, b in comps:
        cells = []
        for ph in [None, "growth", "peak", "decline"]:
            p, lo, hi = boot_ratio(sc, a, b, rng, None if ph is None else sc.phase == ph)
            out["ratios"][f"{a}/{b}/{ph or 'all'}"] = [round(p, 4), round(lo, 4), round(hi, 4)]
            cells.append(f"{p:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(f"{LABEL[a]} / {LABEL[b]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{TAB}/ratios.tex", "w").write("\n".join(lines))

    # ---- Table 3: by horizon
    hz = sc.groupby(["horizon", "model"]).agg(wis=("wis", "mean"), cov95=("cov95", "mean")).unstack("model")
    out["by_horizon"] = {int(h): {m: [round(hz.loc[h, ("wis", m)], 2), round(hz.loc[h, ("cov95", m)], 3)] for m in ORDER}
                         for h in hz.index}
    lines = [r"\begin{tabular}{l" + "rr" * 4 + "}", r"\toprule",
             " & " + " & ".join([rf"\multicolumn{{2}}{{c}}{{{LABEL[m]}}}" for m in ORDER]) + r" \\",
             " ".join([rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(4)]),
             "Horizon & " + " & ".join(["WIS & 95\\%"] * 4) + r" \\", r"\midrule"]
    for h in hz.index:
        lines.append(f"{int(h)} & " + " & ".join(f"{hz.loc[h, ('wis', m)]:.1f} & {hz.loc[h, ('cov95', m)]:.2f}" for m in ORDER) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{TAB}/horizon.tex", "w").write("\n".join(lines))

    # ---- share of location-date-horizon cases where hybrid beats each comparator
    piv = sc.pivot_table(index=["reference_date", "location", "horizon"], columns="model", values="wis")
    out["win_share"] = {m: round(float((piv.HybridUDE < piv[m]).mean()), 4) for m in ORDER[1:]}
    out["phase_counts"] = sc[sc.model == "HybridUDE"].phase.value_counts().to_dict()
    # ---- Table 4: model development on 2024-25
    import glob
    rows = []
    for f in sorted(glob.glob(f"{RES}/tuning_*.csv")):
        t = pd.read_csv(f)
        k = t.wis.idxmin()
        tag = os.path.basename(f)[7:-4]
        out["tuning_" + tag] = t.round(4).to_dict(orient="list")
        rows.append((tag, t.sigma[k], t.wis[k], t.cov50[k], t.cov95[k]))
    def desc(tag):
        if tag == "MechSIR":
            return "Mechanistic SIR", "--", "--", "--"
        p = tag.split("_")
        return ("Hybrid SIR--NN", "state + phase" if p[1] == "state" else "phase only",
                p[2].replace("lam", ""), "shared" if tag.endswith("shared") else "per location")
    lines = [r"\begin{tabular}{llrlrrrr}", r"\toprule",
             r"Model & NN inputs & $\lambda_f$ & NN & $\hat\sigma$ & WIS & 50\% cov. & 95\% cov. \\", r"\midrule"]
    for tag, sg, w, c5, c9 in sorted(rows, key=lambda r: r[2]):
        a, b, c, d = desc(tag)
        lines.append(f"{a} & {b} & {c} & {d} & {sg:.1f} & {w:.1f} & {c5:.3f} & {c9:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{TAB}/tuning.tex", "w").write("\n".join(lines))
    json.dump(out, open(f"{RES}/summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
