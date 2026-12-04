"""Tissue-anchored AIF error budget per arm (log scale, protocol-centred, same-protocol pairs; needs
extract_aif.py). Writes <OUT>/error_budget.csv.

Model: log A = log P + e_A (AIF feature), log T = log P + f + e_T (tissue feature of the same
session), P the true plasma level, e_A independent of the tissue terms. Then Cov(T, A) = Var(P),
and the AIF error variance is Var(A) - Cov(T, A), split into the part that is stable within a
subject (inflates ICC, hurts accuracy) and the part that changes between visits (lowers both).
Tail: A = AIF late tail, T = GM late tail (sets Ktrans). First pass: AIF and GM first-pass areas
(sets vp). 1000 subject bootstraps.

    python error_budget.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, OUT, load_features, same_protocol_pairs  # noqa: E402

F = load_features()
pairs = same_protocol_pairs()
rng = np.random.default_rng(1)


def arrays(arm, kt, ka):
    rows = []
    for p in pairs:
        A, B = F.get((arm, p["subject"], p["session_a"])), F.get((arm, p["subject"], p["session_b"]))
        if A and B and min(A[kt], B[kt], A[ka], B[ka]) > 0:
            rows.append((p["subject"], p["protocol_a"], np.log(A[kt]), np.log(B[kt]), np.log(A[ka]), np.log(B[ka])))
    return rows


def budget(rows):
    pr = np.array([r[1] for r in rows]); x = np.array([r[2:] for r in rows], dtype=float)
    for g in set(pr):
        s = pr == g; x[s, 0:2] -= x[s, 0:2].mean(); x[s, 2:4] -= x[s, 2:4].mean()
    t1, t2, a1, a2 = x.T
    aw = np.mean((a2 - a1) ** 2) / 2; cw = np.mean((t2 - t1) * (a2 - a1)) / 2
    ab = np.var((a1 + a2) / 2, ddof=1) - aw / 2; cb = np.cov((t1 + t2) / 2, (a1 + a2) / 2)[0, 1] - cw / 2
    return np.array([ab - cb, aw - cw, cb, cw])  # stable error, session error, Var_b(P), Var_w(P)


def boot(rows, B=1000):
    idx = np.arange(len(rows)); est = budget(rows)
    bs = np.array([budget([rows[i] for i in rng.choice(idx, len(idx))]) for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return est, lo, hi, bs


rows_out = []
for label, kt, ka in (("TAIL (Ktrans)", "Ttail_GM", "tail"), ("FIRST PASS (vp)", "Tfp_GM", "fp")):
    print(f"\n{label}: AIF error variance x100 [95% CI]; plasma variance as a check (should agree across arms)")
    print(f"{'arm':28s} {'stable error':>20s} {'session error':>20s} {'total error SD':>16s} | Var_b(P) Var_w(P)")
    for arm in ARMS:
        est, lo, hi, bs = boot(arrays(arm, kt, ka))
        tot = np.sqrt(np.clip(bs[:, 0] + bs[:, 1], 0, None)); tot_e = np.sqrt(max(est[0] + est[1], 0))
        print(f"{arm:28s} {100 * est[0]:6.2f} [{100 * lo[0]:5.2f},{100 * hi[0]:5.2f}] {100 * est[1]:6.2f} [{100 * lo[1]:5.2f},{100 * hi[1]:5.2f}] "
              f"{tot_e:5.2f} [{np.percentile(tot, 2.5):.2f},{np.percentile(tot, 97.5):.2f}] | {100 * est[2]:6.2f} {100 * est[3]:6.2f}")
        rows_out.append(dict(feature=ka, arm=arm, stable=est[0], stable_lo=lo[0], stable_hi=hi[0], session=est[1], session_lo=lo[1],
                             session_hi=hi[1], total_sd=tot_e, total_sd_lo=np.percentile(tot, 2.5), total_sd_hi=np.percentile(tot, 97.5),
                             var_b_plasma=est[2], var_w_plasma=est[3]))
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "error_budget.csv", "w", newline="") as h:
    w = csv.DictWriter(h, list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
