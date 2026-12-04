"""Shared paths and helpers for the Ktrans/vp trade-off analysis (soft test-retest, experiment 38 arms).

Paths come from environment variables, defaulting to the network drive:
  SOFTRETEST_ROOT          derivatives/rocketship-softretest
  SOFTRETEST_TRADEOFF_AIF  per-session AIF and tissue curves written by extract_aif.py (scratch)
  SOFTRETEST_TRADEOFF_OUT  result tables
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "python"))

ROOT = Path(os.environ.get("SOFTRETEST_ROOT", "/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/rocketship-softretest"))
AIF_DIR = Path(os.environ.get("SOFTRETEST_TRADEOFF_AIF", Path.home() / "scratch/softretest/tradeoff/aif"))
OUT = Path(os.environ.get("SOFTRETEST_TRADEOFF_OUT", ROOT / "soft/reports/2026-12-04_ktrans_vp_tradeoff"))
REPORT = ROOT / "soft/reports/2026-12-03_pooled_merged/combat_z3_refit_7arms"
TABLES = ROOT / "soft/tables_merged_7arms"
TABLES_NOFLOOR = ROOT / "soft/tables_merged_7arms_nofloor"
ARMS = ["autoaif-top20", "autoaif-top20-rawaif", "ss-top20", "ss-square", "ss-square-baseline",
        "ss-square_fitness", "ss-square_fitness-baseline"]
REF = ARMS[0]
INPUTS = {a: a for a in ARMS}
INPUTS["autoaif-top20-rawaif"] = "autoaif-top20"


def icc21(a, b):
    x = np.c_[a, b]; n, k = x.shape; gm = x.mean()
    msr = k * np.sum((x.mean(1) - gm) ** 2) / (n - 1); msc = n * np.sum((x.mean(0) - gm) ** 2) / (k - 1)
    mse = np.sum((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def read_roi(path=TABLES / "roi_medians.csv"):
    """(arm, subject, session, region, parameter) -> regional Patlak value."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["model"] == "patlak" and r["value"] not in ("", "nan"):
            out[(r["pipeline"], r["subject"], r["session"], r["region"], r["parameter"])] = float(r["value"])
    return out


def same_protocol_pairs():
    return [p for p in csv.DictReader(open(ROOT / "soft/pairs_merged.tsv"), delimiter="\t") if p["pair_class"] == "same_protocol"]


def report_pairs():
    """Experiment 38 analysed pairs (ComBat, exclusions): (arm, region, parameter) -> {subject: (first, second)}."""
    out = {}
    for r in csv.DictReader(open(REPORT / "pairs.csv")):
        if r["pair_class"] == "same_protocol" and r["model"] == "patlak":
            out.setdefault((r["arm"], r["region"], r["parameter"]), {})[r["subject"]] = (float(r["first"]), float(r["second"]))
    return out


def cumtrapz(y, t):
    out = np.zeros_like(y); out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t)); return out


def curve_features(path):
    """AIF peak, first-pass area (peak -0.5/+1 min), late tail (last 5 min), area; tissue tail and
    first pass for GM and WM; Patlak of the regional mean curves."""
    d = np.load(path); t = d["timer"]; cp = d["Cp_use"]
    t_pk = t[int(np.argmax(cp))]
    fp = (t >= t_pk - 0.5) & (t <= t_pk + 1.0)
    tail = t >= t[-1] - 5.0
    out = dict(peak=cp.max(), fp=np.trapezoid(cp[fp], t[fp]), tail=cp[tail].mean(), auc=np.trapezoid(cp, t),
               raw_peak=d["CpROI"].max(), raw_tail=d["CpROI"][tail].mean())
    X = np.c_[cp, cumtrapz(cp, t)]
    keep = t > 0
    for reg in ("GM", "WM"):
        ct = d[f"ct_{reg}"]
        b = np.linalg.lstsq(X[keep], ct[keep], rcond=None)[0]
        out[f"K_{reg}"], out[f"vp_{reg}"] = b[1], b[0]
        out[f"Ttail_{reg}"] = ct[tail].mean(); out[f"Tfp_{reg}"] = np.trapezoid(ct[fp], t[fp])
    return out


def load_features():
    F = {}
    for arm in ARMS:
        for f in sorted((AIF_DIR / arm).glob("*.npz")):
            sub, ses = f.stem.rsplit("_", 1)
            try:
                F[(arm, sub, ses)] = curve_features(f)
            except (KeyError, ValueError):
                pass
    return F


def paired_log(pairs, get, centre=True, outlier_z=None, log=True):
    """Both visits of each pair for a getter (subject, session) -> value; log, protocol-centred,
    optional robust outlier removal on pair mean and difference."""
    a, b, pr = [], [], []
    for p in pairs:
        x, y = get(p["subject"], p["session_a"]), get(p["subject"], p["session_b"])
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y) and (not log or (x > 0 and y > 0)):
            a.append(np.log(x) if log else x); b.append(np.log(y) if log else y); pr.append(p["protocol_a"])
    a, b, pr = np.array(a), np.array(b), np.array(pr)
    if centre:
        for g in set(pr):
            s = pr == g; m = np.r_[a[s], b[s]].mean(); a[s] -= m; b[s] -= m
    if outlier_z:
        z = lambda v: np.abs(v - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))))
        keep = (z((a + b) / 2) < outlier_z) & (z(a - b) < outlier_z)
        a, b = a[keep], b[keep]
    return a, b
