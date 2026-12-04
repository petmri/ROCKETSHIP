"""Is the vessel-probe artefact (rho * vp) subject-stable, and does removing it change the Ktrans ICC?
Needs <OUT>/vessel_probe.csv (vessel_probe.py).

1. All same-protocol pairs, raw regional medians, protocol-centred: ICC of rho, of K and of
   K - rho*vp; session correlation of rho and rho*vp with K.
2. Share of GM Ktrans that rho*vp accounts for (median of rho*vp / K).
3. The experiment 38 analysed subjects (motion and 3-SD outliers removed there), values standardised
   within protocol (location and scale, a stand-in for ComBat): ICC of K, K - rho*vp and vp.

    python probe_correction.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, OUT, REPORT, icc21, read_roi, same_protocol_pairs  # noqa: E402

probe = {(r["arm"], r["subject"], r["session"]): float(r["rho"]) for r in csv.DictReader(open(OUT / "vessel_probe.csv"))}
roi = read_roi()
pairs = same_protocol_pairs()
pmap = {p["subject"]: p for p in pairs}


def corrected(arm, reg):
    def f(s, e):
        k, v = roi.get((arm, s, e, reg, "Ktrans")), roi.get((arm, s, e, reg, "vp"))
        if (arm, s, e) not in probe or k is None or v is None:
            return None
        return k - probe[(arm, s, e)] * v
    return f


def paired(fn, subjects=None, scale=False):
    """Both visits; centred (and with scale=True standardised) within protocol."""
    a, b, pr = [], [], []
    for p in (pairs if subjects is None else [pmap[s] for s in sorted(subjects)]):
        x, y = fn(p["subject"], p["session_a"]), fn(p["subject"], p["session_b"])
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            a.append(x); b.append(y); pr.append(p["protocol_a"])
    a, b, pr = np.array(a), np.array(b), np.array(pr)
    for g in set(pr):
        sel = pr == g; allv = np.r_[a[sel], b[sel]]; m = allv.mean(); sd = (allv.std() or 1.0) if scale else 1.0
        a[sel] = (a[sel] - m) / sd; b[sel] = (b[sel] - m) / sd
    return a, b


print("1. all same-protocol pairs, raw, protocol-centred")
print(f"{'arm':28s} ICC rho | ICC K_GM  K_GM-rho*vp_GM  (n) | ICC K_WM  K_WM-rho*vp_WM | r_sess(rho, K_GM) r_sess(rho*vp, K_GM)")
for arm in ARMS:
    out = [icc21(*paired(lambda s, e: probe.get((arm, s, e))))]
    for reg in ("GM", "WM"):
        a, b = paired(lambda s, e: roi.get((arm, s, e, reg, "Ktrans"))); c, d = paired(corrected(arm, reg))
        out += [icc21(a, b), icc21(c, d), len(c)]
    ks = [(s, e) for (a_, s, e) in probe if a_ == arm and (arm, s, e, "GM", "Ktrans") in roi and (arm, s, e, "GM", "vp") in roi]
    rr = np.array([probe[(arm, s, e)] for s, e in ks]); kk = np.array([roi[(arm, s, e, "GM", "Ktrans")] for s, e in ks])
    vv = np.array([roi[(arm, s, e, "GM", "vp")] for s, e in ks])
    print(f"{arm:28s} {out[0]:6.2f}  | {out[1]:7.2f} {out[2]:10.2f}       ({out[3]}) | {out[4]:7.2f} {out[5]:10.2f}      | "
          f"{np.corrcoef(rr, kk)[0, 1]:+.2f}   {np.corrcoef(rr * vv, kk)[0, 1]:+.2f}")

print("\n2. share of GM Ktrans accounted for by rho*vp (median of rho*vp/K)")
for arm in ARMS:
    x = [probe[(arm, s, e)] * roi[(arm, s, e, "GM", "vp")] / roi[(arm, s, e, "GM", "Ktrans")]
         for (a_, s, e) in probe if a_ == arm and (arm, s, e, "GM", "Ktrans") in roi and (arm, s, e, "GM", "vp") in roi]
    print(f"  {arm:28s} {np.median(x):.2f}")

kept = {}
for r in csv.DictReader(open(REPORT / "pairs.csv")):
    if r["pair_class"] == "same_protocol" and r["model"] == "patlak":
        kept.setdefault((r["arm"], r["region"], r["parameter"]), set()).add(r["subject"])
print("\n3. experiment 38 analysed subjects, standardised within protocol")
print(f"{'arm':28s} reg | ICC K  ICC(K - rho*vp) | ICC vp | r_sess(rho*vp, K) | n")
for reg in ("GM", "WM"):
    for arm in ARMS:
        subj = kept[(arm, reg, "Ktrans")] & kept[(arm, reg, "vp")]
        g = lambda s, e, par: roi.get((arm, s, e, reg, par))  # noqa: E731
        a, b = paired(lambda s, e: g(s, e, "Ktrans"), subj, scale=True)
        c, d = paired(corrected(arm, reg), subj, scale=True)
        e_, f_ = paired(lambda s, e: g(s, e, "vp"), subj, scale=True)
        ks = [(s, pmap[s][x]) for s in subj for x in ("session_a", "session_b") if (arm, s, pmap[s][x]) in probe]
        rv = np.array([probe[(arm, s, e)] * g(s, e, "vp") for s, e in ks]); kk = np.array([g(s, e, "Ktrans") for s, e in ks])
        print(f"{arm:28s} {reg}  | {icc21(a, b):5.2f}  {icc21(c, d):8.2f}        | {icc21(e_, f_):5.2f}  | {np.corrcoef(rv, kk)[0, 1]:+.2f}             | {len(a)}")
