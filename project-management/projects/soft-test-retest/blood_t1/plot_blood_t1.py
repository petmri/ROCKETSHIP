"""Summary tables and figures for the soft test-retest blood-T1 arms.

    python plot_blood_t1.py [<report folder> [<blood_t1 folder> [<out folder>]]]

Defaults (under SOFTRETEST_ROOT, the network drive): soft/reports/2026-12-04_blood_t1/combat_z3_refit,
soft/blood_t1, and <report>/figures. Prints the ICC per arm and the contrasts against the reference
arm of the report; writes blood_t1_icc.png (ICC with 95% CI per arm, region and parameter) and
blood_t1_visits.png (blood T1 at visit 1 and visit 2 for the measured value and two of the arms).
"""
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(os.environ.get("SOFTRETEST_ROOT", "/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/rocketship-softretest"))
rep = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "soft/reports/2026-12-04_blood_t1/combat_z3_refit"
bt1 = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "soft/blood_t1"
out = Path(sys.argv[3]) if len(sys.argv) > 3 else rep / "figures"
out.mkdir(parents=True, exist_ok=True)

ARMS = ["autoaif-top20", "ss-square_fitness-baseline", "sqfb-bt1-measured", "sqfb-bt1-fixed", "sqfb-bt1-roimedian",
        "sqfb-bt1-shrink-phys", "sqfb-bt1-shrink-data", "sqfb-bt1-outlier", "sqfb-bt1-sexhct", "sqfb-bt1-subjmean",
        "sqfb-bt1-ampnorm"]
LABEL = {"autoaif-top20": "production mask (exp 38 reference)", "ss-square_fitness-baseline": "0 · measured (exp 38 fits)",
         "sqfb-bt1-measured": "0 · measured (refit)", "sqfb-bt1-fixed": "1 · fixed 1629 ms", "sqfb-bt1-roimedian": "2 · ROI median",
         "sqfb-bt1-shrink-phys": "3 · shrink, physiological", "sqfb-bt1-shrink-data": "4 · shrink, data-driven",
         "sqfb-bt1-outlier": "5 · clamp outliers", "sqfb-bt1-sexhct": "6 · sex-specific Hct", "sqfb-bt1-subjmean": "diag · subject mean",
         "sqfb-bt1-ampnorm": "7 · AIF tail normalised"}
ink, muted, surface, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

metrics = [r for r in csv.DictReader(open(rep / "metrics.csv")) if r["pair_class"] == "same_protocol" and r["model"] == "patlak"]
contr = [r for r in csv.DictReader(open(rep / "contrasts.csv")) if r["pair_class"] == "same_protocol" and r["model"] == "patlak"]
M = {(r["arm"], r["region"], r["parameter"]): r for r in metrics}
C = {(r["arm"], r["region"], r["parameter"]): r for r in contr}
arms = [a for a in ARMS if any(k[0] == a for k in M)]
ref = contr[0]["reference_arm"] if contr else None
f = lambda x: float(x) if x not in ("", None) else np.nan  # noqa: E731

print(f"same_protocol pairs, ComBat; contrasts against {ref}")
for par in ("Ktrans", "vp"):
    for reg in ("GM", "WM"):
        print(f"\n{par} {reg}: arm | n | ICC [95% CI] | wCV(log) | dICC vs ref [CI] | wSD ratio [CI] | verdict")
        for a in arms:
            m, c = M.get((a, reg, par)), C.get((a, reg, par))
            if m is None:
                continue
            line = f"  {LABEL.get(a, a):36s} {m['n']:>4s} | {f(m['ICC_2_1']):5.2f} [{f(m['ICC_2_1_ci_low']):5.2f}, {f(m['ICC_2_1_ci_high']):5.2f}] | {f(m['wCV_log']):.3f}"
            if c:
                line += (f" | {f(c['ICC_diff']):+5.2f} [{f(c['ICC_diff_ci_low']):+5.2f}, {f(c['ICC_diff_ci_high']):+5.2f}] | "
                         f"{f(c['wSD_ratio_centered']):.2f} [{f(c['wSD_ratio_centered_ci_low']):.2f}, {f(c['wSD_ratio_centered_ci_high']):.2f}] | {c['verdict']}")
            print(line)


def style(ax):
    ax.set_facecolor(surface)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbcb6")
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 4, figsize=(13, 0.42 * len(arms) + 1.6), facecolor=surface, sharey=True)
y = np.arange(len(arms))[::-1]
for ax, (par, reg) in zip(axes, (("Ktrans", "GM"), ("Ktrans", "WM"), ("vp", "GM"), ("vp", "WM"))):
    style(ax)
    base = f(M[(ref, reg, par)]["ICC_2_1"]) if ref and (ref, reg, par) in M else None
    if base is not None:
        ax.axvline(base, color=muted, lw=1, ls=(0, (3, 3)))
    for yi, a in zip(y, arms):
        m = M.get((a, reg, par))
        if m is None:
            continue
        col = muted if a in ("autoaif-top20", ref) else BLUE
        ax.plot([f(m["ICC_2_1_ci_low"]), f(m["ICC_2_1_ci_high"])], [yi, yi], color=col, lw=2, solid_capstyle="round", alpha=0.55)
        ax.plot(f(m["ICC_2_1"]), yi, "o", ms=8, color=col, mec=surface, mew=2)
        ax.text(f(m["ICC_2_1_ci_high"]) + 0.02, yi, f"{f(m['ICC_2_1']):.2f}", va="center", fontsize=8, color=ink)
    ax.set_title(f"{par} {reg}", loc="left", color=ink, fontsize=10.5)
    ax.set_xlim(-0.3, 0.85)
    ax.set_xlabel("ICC(2,1), 95% CI", color=muted, fontsize=9)
axes[0].set_yticks(y, [LABEL.get(a, a) for a in arms], color=ink, fontsize=9)
fig.suptitle("Blood-T1 arms on the ss-square_fitness-baseline mask: test-retest ICC (same-protocol pairs, ComBat); dashed = arm 0",
             color=ink, fontsize=11.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out / "blood_t1_icc.png", dpi=130, facecolor=surface)

rows = list(csv.DictReader(open(bt1 / "blood_t1_values.tsv"), delimiter="\t"))
V = {(r["subject"], r["session"]): r for r in rows}
pairs = [p for p in csv.DictReader(open(ROOT / "soft/pairs_merged.tsv"), delimiter="\t") if p["pair_class"] == "same_protocol"]
COL = {"SIE16": BLUE, "GE10": ORANGE, "pooled": AQUA}
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor=surface, sharex=True, sharey=True)
for ax, (key, title) in zip(axes, (("measured_ms", "measured (arm 0)"), ("shrink-data", "shrink, data-driven (arm 4)"),
                                   ("outlier", "clamp outliers (arm 5)"))):
    style(ax); ax.grid(axis="y", color=grid, lw=0.6)
    for g, col in COL.items():
        pts = [(float(V[(p["subject"], p["session_a"])][key]), float(V[(p["subject"], p["session_b"])][key]))
               for p in pairs if (p["subject"], p["session_a"]) in V and (p["subject"], p["session_b"]) in V
               and V[(p["subject"], p["session_a"])]["group"] == g]
        if pts:
            a, b = np.array(pts).T
            ax.plot(a / 1000, b / 1000, "o", ms=6, color=col, mec=surface, mew=1, alpha=0.85, label=f"{g} ({len(pts)} pair{'' if len(pts) == 1 else 's'})")
    lim = (1.2, 3.4)
    ax.plot(lim, lim, color=muted, lw=0.8)
    ax.axhline(1.629, color=muted, lw=0.8, ls=(0, (3, 3))); ax.axvline(1.629, color=muted, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(title, loc="left", color=ink, fontsize=10.5)
    ax.set_xlabel("blood T1, visit 1 (s)", color=muted, fontsize=9)
axes[0].set_ylabel("blood T1, visit 2 (s)", color=muted, fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.suptitle("Blood T1 per same-protocol pair (dashed: 1629 ms, Lu 2004 at Hct 0.45)", color=ink, fontsize=11.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.08, 1, 0.93))
fig.savefig(out / "blood_t1_visits.png", dpi=130, facecolor=surface)
print(f"\nfigures -> {out}")
