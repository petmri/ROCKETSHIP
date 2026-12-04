"""Figures for the Ktrans/vp ICC trade-off entry.

    python plot_tradeoff.py [<folder with error_budget.csv, sim_budget_arms.csv> [<out folder>]]
                                   (default <OUT> and <OUT>/figures)

tradeoff_error_budget.png: tissue-anchored AIF error variance per arm, split into the part that
repeats within a subject (stable) and the part that changes between visits (session).
tradeoff_simulation.png: simulated arms with those budgets, 200 replicates of 100 subjects:
Ktrans ICC, Ktrans accuracy (r with the true subject value) and vp ICC.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT  # noqa: E402

src = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
out = Path(sys.argv[2]) if len(sys.argv) > 2 else src / "figures"
out.mkdir(parents=True, exist_ok=True)
ink, muted, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
STABLE, SESSION = "#2a78d6", "#eb6834"
ARMS = ["autoaif-top20", "autoaif-top20-rawaif", "ss-top20", "ss-square", "ss-square-baseline",
        "ss-square_fitness", "ss-square_fitness-baseline"]
LABEL = {"autoaif-top20": "reference (production mask)", "autoaif-top20-rawaif": "raw AIF"}


def style(ax):
    ax.set_facecolor(surface)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbcb6")
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)


rows = list(csv.DictReader(open(src / "error_budget.csv")))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=surface, sharey=True)
titles = {"tail": "AIF late tail (sets Ktrans)", "fp": "AIF first pass (sets vp)"}
for ax, feature in zip(axes, ("tail", "fp")):
    style(ax)
    data = {r["arm"]: r for r in rows if r["feature"] == feature}
    y = np.arange(len(ARMS))[::-1]
    st = np.array([max(float(data[a]["stable"]), 0) for a in ARMS]) * 100
    se = np.array([max(float(data[a]["session"]), 0) for a in ARMS]) * 100
    ax.barh(y, st, height=0.62, color=STABLE, edgecolor=surface, linewidth=2, label="repeats within subject (raises ICC)")
    ax.barh(y, se, left=st, height=0.62, color=SESSION, edgecolor=surface, linewidth=2, label="changes between visits (lowers ICC)")
    for yi, a, s1, s2 in zip(y, ARMS, st, se):
        ax.text(s1 + s2 + 0.25, yi, f"SD {float(data[a]['total_sd']):.2f}", va="center", fontsize=8.5, color=muted)
    ax.set_yticks(y, [LABEL.get(a, a) for a in ARMS], color=ink, fontsize=9)
    ax.set_xlabel("AIF error variance, log scale (×10⁻²)", color=muted, fontsize=9.5)
    ax.set_title(titles[feature], loc="left", color=ink, fontsize=10.5)
    ax.set_xlim(0, 14)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=2)
fig.suptitle("AIF error per arm, anchored on the same session's tissue curve (same-protocol pairs, GM)",
             color=ink, fontsize=11.5, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(out / "tradeoff_error_budget.png", dpi=130, facecolor=surface)

sim = list(csv.DictReader(open(src / "sim_budget_arms.csv")))
SIM_ARMS = ["reference", "ss-square", "ss-square_fitness-baseline"]
COLORS = {"reference": muted, "ss-square": STABLE, "ss-square_fitness-baseline": SESSION}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), facecolor=surface, sharey=True)
for ax, (key, title) in zip(axes, (("K_icc", "Ktrans ICC"), ("K_r_true", "Ktrans accuracy (r with truth)"),
                                   ("vp_icc", "vp ICC"))):
    style(ax)
    for i, arm in enumerate(SIM_ARMS):
        v = np.array([float(r[key]) for r in sim if r["arm"] == arm])
        yi = len(SIM_ARMS) - 1 - i
        ax.plot(np.percentile(v, [2.5, 97.5]), [yi, yi], color=COLORS[arm], lw=2, solid_capstyle="round")
        ax.plot(v.mean(), yi, "o", ms=9, color=COLORS[arm], mec=surface, mew=2)
        ax.text(v.mean(), yi + 0.22, f"{v.mean():.2f}", ha="center", fontsize=8.5, color=ink)
    ax.set_title(title, loc="left", color=ink, fontsize=10.5)
    ax.set_ylim(-0.6, len(SIM_ARMS) - 0.4)
axes[0].set_yticks(range(len(SIM_ARMS))[::-1], ["reference-like", "ss-square-like", "ss-square_fitness-baseline-like"],
                   color=ink, fontsize=9)
fig.suptitle("Simulation with the measured AIF error budgets: 200 replicates of 100 subjects (mean, 95% range)",
             color=ink, fontsize=11.5, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(out / "tradeoff_simulation.png", dpi=130, facecolor=surface)
