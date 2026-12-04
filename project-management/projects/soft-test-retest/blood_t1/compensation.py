"""Does the per-session measured blood T1 cancel other error? For each alternative arm,
log K_meas = log K_alt + d, where d is the effect of using the measured blood T1 instead.

Over same-protocol pairs (raw regional medians, log, centred within protocol):
  Var_w(K_meas) = Var_w(K_alt) + Var_w(d) + 2 Cov_w(K_alt, d)   (within subject: visit changes)
and the same between subjects (pair means). A negative r(K_alt, d) means the measured blood T1
cancels variation present with the alternative value.

    python compensation.py [<tables folder>]      (default <SOFTRETEST_ROOT>/soft/tables_blood_t1)
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("SOFTRETEST_ROOT", "/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/rocketship-softretest"))
tables = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "soft/tables_blood_t1"
MEASURED = "sqfb-bt1-measured"
ALTERNATIVES = ("fixed", "shrink-phys", "shrink-data", "sexhct", "subjmean", "ampnorm")

T = {}
for r in csv.DictReader(open(tables / "roi_medians.csv")):
    if r["model"] == "patlak" and r["value"] not in ("", "nan") and float(r["value"]) > 0:
        T[(r["pipeline"], r["subject"], r["session"], r["region"], r["parameter"])] = np.log(float(r["value"]))
pairs = [p for p in csv.DictReader(open(ROOT / "soft/pairs_merged.tsv"), delimiter="\t") if p["pair_class"] == "same_protocol"]


def within(u1, u2, v1, v2):
    return np.mean((u2 - u1) * (v2 - v1)) / 2


def between(u1, u2, v1, v2):
    return np.cov((u1 + u2) / 2, (v1 + v2) / 2)[0, 1] - within(u1, u2, v1, v2) / 2


def corr(c, a, b):
    return c / np.sqrt(a * b) if a > 0 and b > 0 else np.nan


print("variances x100 (log scale); 'measured' is the measured blood T1, 'alt' the arm, d = measured - alt")
for par in ("Ktrans", "vp"):
    for reg in ("GM", "WM"):
        print(f"\n{par} {reg}: arm | n | within: measured alt d  r(alt,d) | between: measured alt d  r(alt,d)")
        for alt in ALTERNATIVES:
            arm = f"sqfb-bt1-{alt}"
            rows = []
            for p in pairs:
                ks = [(p["subject"], p[s]) for s in ("session_a", "session_b")]
                v = [(T.get((MEASURED, *k, reg, par)), T.get((arm, *k, reg, par))) for k in ks]
                if all(x is not None and y is not None for x, y in v):
                    rows.append((p["protocol_a"], v[0][0], v[1][0], v[0][1], v[1][1]))
            pr = np.array([r[0] for r in rows]); x = np.array([r[1:] for r in rows])
            for g in set(pr):
                s = pr == g; x[s, :2] -= x[s, :2].mean(); x[s, 2:] -= x[s, 2:].mean()
            m1, m2, a1, a2 = x.T; d1, d2 = m1 - a1, m2 - a2
            W = [within(*u, *u) for u in ((m1, m2), (a1, a2), (d1, d2))] + [within(a1, a2, d1, d2)]
            B = [between(*u, *u) for u in ((m1, m2), (a1, a2), (d1, d2))] + [between(a1, a2, d1, d2)]
            # subjmean gives both visits the same blood T1, so d has no meaningful between-subject part
            bpart = "   n/a (both visits share the value)" if alt == "subjmean" else \
                f"{100 * B[0]:6.2f} {100 * B[1]:6.2f} {100 * B[2]:6.2f}  {corr(B[3], B[1], B[2]):+.2f}"
            print(f"  {alt:12s} {len(rows):3d} | {100 * W[0]:6.2f} {100 * W[1]:6.2f} {100 * W[2]:6.2f}  {corr(W[3], W[1], W[2]):+.2f} | {bpart}")
