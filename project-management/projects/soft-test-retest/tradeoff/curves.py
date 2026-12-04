"""Ktrans/vp trade-off from the curves (needs extract_aif.py): which AIF features move between arms
and how they enter the fit.

Per arm and session: fitted AIF peak, first-pass area (peak -0.5 to +1 min), late tail (last 5 min),
total area; regional tissue curves (GM, WM; identical across arms); a Patlak fit of the regional mean
curves. Then, over same-protocol pairs, between- and within-subject (co)variances of the log features.

    python curves.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, load_features, same_protocol_pairs  # noqa: E402

F = load_features()
pairs = same_protocol_pairs()
print("sessions per arm:", {arm: sum(k[0] == arm for k in F) for arm in ARMS})


def comps(arm, kx, ky=None):
    """Between- and within-subject (co)variance of log features over same-protocol pairs."""
    ky = ky or kx; a1, a2, b1, b2 = [], [], [], []
    for p in pairs:
        A, B = F.get((arm, p["subject"], p["session_a"])), F.get((arm, p["subject"], p["session_b"]))
        if not A or not B or min(A[kx], B[kx], A[ky], B[ky]) <= 0:
            continue
        a1.append(np.log(A[kx])); a2.append(np.log(B[kx])); b1.append(np.log(A[ky])); b2.append(np.log(B[ky]))
    a1, a2, b1, b2 = map(np.array, (a1, a2, b1, b2))
    cw = np.mean((a2 - a1) * (b2 - b1)) / 2
    cb = np.cov((a1 + a2) / 2, (b1 + b2) / 2)[0, 1] - cw / 2
    return cb, cw, len(a1)


def icc(arm, k):
    vb, vw, n = comps(arm, k)
    return vb / (vb + vw)


print("\n1. repeatability (ICC of log, same-protocol pairs) of AIF features and regional Patlak")
keys = ["peak", "fp", "tail", "auc", "raw_peak", "raw_tail", "K_GM", "vp_GM", "K_WM", "vp_WM"]
print(f"{'arm':28s} " + " ".join(f"{k:>8s}" for k in keys))
for arm in ARMS:
    print(f"{arm:28s} " + " ".join(f"{icc(arm, k):8.2f}" for k in keys))
print(f"{'tissue (any arm)':28s} " + " ".join(f"{icc(ARMS[0], k):8.2f}" for k in ("Ttail_GM", "Tfp_GM", "Ttail_WM", "Tfp_WM"))
      + "   (Ttail_GM Tfp_GM Ttail_WM Tfp_WM)")

print("\n2. log K_GM ~ log Ttail_GM - log(AIF tail): variance budget, between (b) and within (w), x100")
for arm in ARMS:
    Tb, Tw, _ = comps(arm, "Ttail_GM"); Ab, Aw, _ = comps(arm, "tail"); Cb, Cw, _ = comps(arm, "Ttail_GM", "tail")
    Kb, Kw, n = comps(arm, "K_GM")
    print(f"{arm:28s} n={n} | K b {100 * Kb:5.2f} w {100 * Kw:5.2f} | T b {100 * Tb:5.2f} w {100 * Tw:5.2f} | "
          f"A b {100 * Ab:5.2f} w {100 * Aw:5.2f} | Cov(T,A) b {100 * Cb:+5.2f} w {100 * Cw:+5.2f}")
print("\n3. same for vp_GM with first-pass areas (tissue Tfp, AIF fp)")
for arm in ARMS:
    Tb, Tw, _ = comps(arm, "Tfp_GM"); Ab, Aw, _ = comps(arm, "fp"); Cb, Cw, _ = comps(arm, "Tfp_GM", "fp")
    Vb, Vw, n = comps(arm, "vp_GM")
    print(f"{arm:28s} n={n} | vp b {100 * Vb:5.2f} w {100 * Vw:5.2f} | T b {100 * Tb:5.2f} w {100 * Tw:5.2f} | "
          f"A b {100 * Ab:5.2f} w {100 * Aw:5.2f} | Cov(T,A) b {100 * Cb:+5.2f} w {100 * Cw:+5.2f}")

print("\n4. across sessions: r(log AIF feature, log tissue feature), how well the AIF tracks the plasma level the tissue saw")
for arm in ARMS:
    ks = [k for k in F if k[0] == arm]

    def r(x, y):
        ok = [k for k in ks if F[k][x] > 0 and F[k][y] > 0]
        return np.corrcoef([np.log(F[k][x]) for k in ok], [np.log(F[k][y]) for k in ok])[0, 1]
    print(f"{arm:28s} r(tail, Ttail_GM) {r('tail', 'Ttail_GM'):+.2f}  r(tail, Ttail_WM) {r('tail', 'Ttail_WM'):+.2f}  "
          f"r(fp, Tfp_GM) {r('fp', 'Tfp_GM'):+.2f}  r(peak, tail) {r('peak', 'tail'):+.2f}  r(fp, tail) {r('fp', 'tail'):+.2f}")
