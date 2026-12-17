"""Figures for the paper (PDF, written to ../outputs/figures)."""
import os
from datetime import date, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data as D
import score as S

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
COL = {"HybridUDE": "#257de0", "FluSight-ensemble": "#f47230", "MechSIR": "#00b894", "FluSight-baseline": "#f2a600"}
STY = {"HybridUDE": ("-", "o"), "FluSight-ensemble": ("--", "s"), "MechSIR": ("-.", "^"), "FluSight-baseline": (":", "D")}
LAB = {"HybridUDE": "Hybrid SIR–NN (ours)", "MechSIR": "Mechanistic SIR", "FluSight-ensemble": "FluSight-ensemble",
       "FluSight-baseline": "FluSight-baseline"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "legend.frameon": False, "pdf.fonttype": 42})


def fig_data(truth):
    us = truth[truth.location == "US"].copy()
    us["d"] = pd.to_datetime(us.target_end_date)
    us = us.sort_values("d")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.axvspan(pd.Timestamp("2024-11-30"), pd.Timestamp("2025-04-19"), color="#d9d9d9", alpha=0.6, lw=0)
    ax.axvspan(pd.Timestamp("2025-11-22"), pd.Timestamp("2026-06-13"), color="#cfe3f9", alpha=0.8, lw=0)
    ax.plot(us.d, us.value, color=INK, lw=1.5)
    ax.set_yscale("log")
    ax.set_ylabel("Weekly confirmed influenza\nhospital admissions (US)")
    ymax = us.value.max()
    ax.text(pd.Timestamp("2024-12-05"), ymax * 1.15, "tuning (2024–25)", color=INK2, fontsize=8)
    ax.text(pd.Timestamp("2025-11-27"), ymax * 1.15, "evaluation (2025–26)", color=INK2, fontsize=8)
    ax.set_ylim(top=ymax * 2.2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_data.pdf")
    plt.close(fig)


def fig_fans(fc, truth, refs):
    us_t = truth[truth.location == "US"].copy()
    us_t["d"] = pd.to_datetime(us_t.target_end_date)
    fig, axes = plt.subplots(1, len(refs), figsize=(7.2, 2.6), sharey=False)
    for ax, r in zip(axes, refs):
        lo, hi = pd.Timestamp(r) - pd.Timedelta(weeks=8), pd.Timestamp(r) + pd.Timedelta(weeks=4)
        tt = us_t[(us_t.d >= lo) & (us_t.d <= hi)].sort_values("d")
        for j, m in enumerate(["FluSight-ensemble", "HybridUDE"]):
            f = fc[(fc.model == m) & (fc.reference_date == r) & (fc.location == "US")]
            p = f.pivot_table(index="target_end_date", columns="quantile", values="value")
            x = pd.to_datetime(p.index) + pd.Timedelta(days=(-1 if j == 0 else 1))
            ax.fill_between(x, p[0.025], p[0.975], color=COL[m], alpha=0.15, lw=0)
            ax.fill_between(x, p[0.25], p[0.75], color=COL[m], alpha=0.3, lw=0)
            ax.plot(x, p[0.5], color=COL[m], ls=STY[m][0], marker=STY[m][1], ms=4, label=LAB[m])
        ax.plot(tt.d, tt.value, color=INK, lw=1.2, marker="o", ms=2.5, label="Observed (latest)")
        ax.axvline(pd.Timestamp(r) - pd.Timedelta(days=7), color=INK2, lw=0.8, ls=":")
        ax.set_title(f"Reference date {r}", fontsize=8, color=INK)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    axes[0].set_ylabel("US weekly admissions")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIG}/fig_fans.pdf")
    plt.close(fig)


def fig_horizon(sc):
    order = ["HybridUDE", "MechSIR", "FluSight-ensemble", "FluSight-baseline"]
    g = sc.groupby(["horizon", "model"]).agg(wis=("wis", "mean"), cov95=("cov95", "mean"), cov50=("cov50", "mean")).reset_index()
    base = g[g.model == "FluSight-baseline"].set_index("horizon").wis
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for m in order:
        s = g[g.model == m].set_index("horizon")
        kw = dict(color=COL[m], ls=STY[m][0], marker=STY[m][1], ms=5, label=LAB[m])
        axes[0].plot(s.index, s.wis / base, **kw)
        axes[1].plot(s.index, s.cov50, **kw)
        axes[2].plot(s.index, s.cov95, **kw)
    axes[0].set_ylabel("Mean WIS / baseline")
    axes[1].set_ylabel("50% interval coverage")
    axes[2].set_ylabel("95% interval coverage")
    axes[1].axhline(0.5, color=INK2, lw=0.8, ls="--")
    axes[2].axhline(0.95, color=INK2, lw=0.8, ls="--")
    for ax in axes:
        ax.set_xlabel("Horizon (weeks)")
        ax.set_xticks([0, 1, 2, 3])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{FIG}/fig_horizon.pdf")
    plt.close(fig)


def fig_time(sc, truth):
    order = ["HybridUDE", "MechSIR", "FluSight-ensemble"]
    tot = sc.groupby(["reference_date", "model"]).wis.sum().unstack()
    fig, axes = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    us = truth[truth.location == "US"].copy()
    us["d"] = pd.to_datetime(us.target_end_date)
    us = us[(us.d >= "2025-11-01") & (us.d <= "2026-06-20")].sort_values("d")
    axes[0].plot(us.d, us.value, color=INK, lw=1.5)
    axes[0].set_ylabel("US admissions")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    x = pd.to_datetime(tot.index)
    for m in order:
        axes[1].plot(x, tot[m] / tot["FluSight-baseline"], color=COL[m], ls=STY[m][0], marker=STY[m][1], ms=4, label=LAB[m])
    axes[1].axhline(1, color=INK2, lw=0.8, ls="--")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Total WIS / baseline\n(per reference date)")
    axes[1].legend(fontsize=8, ncol=3, loc="upper left")
    axes[1].tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_time.pdf")
    plt.close(fig)


def fig_reff(refs):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    marks = ["o", "s", "^", "D"]
    for k, r in enumerate(refs):
        z = np.load(f"{RES}/fits/HybridUDE/{r}.npz")
        i = list(z["locs"]).index("US")
        w = z["weights"][i]
        T = z["Y"].shape[1]
        d = pd.to_datetime(z["dates"][:T])
        R = (w[:, None] * z["Reff"][i][:, :T]).sum(0)
        f = (w[:, None] * np.exp(z["F"][i][:, :T])).sum(0)
        axes[0].plot(d, R, color=cols[k], marker=marks[k], ms=3, lw=1.5, label=f"fit at {r}")
        axes[1].plot(d, f, color=cols[k], marker=marks[k], ms=3, lw=1.5, label=f"fit at {r}")
    axes[0].axhline(1, color=INK2, lw=0.8, ls="--")
    axes[0].set_ylabel(r"discrete reproduction number $R_n$" + "\n(weekly mean)")
    axes[1].axhline(1, color=INK2, lw=0.8, ls="--")
    axes[1].set_ylabel(r"learned multiplier $e^{g(f_\theta)}$")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_reff.pdf")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    truth = D.load_truth()
    sc = pd.read_csv(f"{RES}/scores.csv", dtype={"location": str})
    refs = sorted(sc.reference_date.unique())
    fc = pd.concat([S.load_own("HybridUDE", refs), D.load_model_forecasts("FluSight-ensemble", refs)])
    fig_data(truth)
    fig_fans(fc, truth, ["2025-12-13", "2025-12-27", "2026-01-17", "2026-03-07"])
    fig_horizon(sc)
    fig_time(sc, truth)
    fig_reff(["2025-12-13", "2025-12-27", "2026-01-17", "2026-03-07"])
    print("figures written")
