"""Where the Ktrans / vp ICC trade-off sits: ICC decomposition and session-level arm shifts.

1. Per arm and region, from the experiment 38 analysed pairs (ComBat, exclusions applied):
   ICC(2,1), between- and within-subject SD of Ktrans and vp, and their coupling across subjects
   (pair means) and within subjects (visit changes).
2. Per session (raw regional medians): features of the fitted AIF from extract_aif.py (peak, late
   tail, first-pass area, total area), written to <OUT>/session_features.csv; per-arm medians.
3. Arm vs reference within a session: change in log Ktrans and log vp, regression on the AIF
   tail and peak/tail changes, and whether the shift repeats within a subject.
4. Per arm, across raw sessions: r(log K, log vp), GM/WM ratios, GM-WM agreement; age
   association from the report.

    python icc_decomposition.py
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, OUT, REF, REPORT, icc21, load_features, read_roi, report_pairs, same_protocol_pairs  # noqa: E402

pairs = report_pairs()
print("1. ICC decomposition (analysed pairs, ComBat). SDs x1e3 for Ktrans")
print(f"{'arm':28s} {'reg':3s} | {'K: ICC':>7s} {'sd_b':>6s} {'sd_w':>6s} | {'vp: ICC':>7s} {'sd_b':>6s} {'sd_w':>6s} | r_subj(K,vp) r_change(K,vp)  n")
for reg in ("GM", "WM"):
    for arm in ARMS:
        out = []
        K = pairs[(arm, reg, "Ktrans")]; V = pairs[(arm, reg, "vp")]
        for D, sc in ((K, 1e3), (V, 1.0)):
            a = np.array([v[0] for v in D.values()]) * sc; b = np.array([v[1] for v in D.values()]) * sc
            sdw = np.sqrt(np.mean((a - b) ** 2) / 2)
            sdb = np.sqrt(max(np.var((a + b) / 2, ddof=1) - sdw ** 2 / 2, 0))
            out.append((icc21(a, b), sdb, sdw))
        common = sorted(set(K) & set(V))
        km = np.array([np.mean(K[s]) for s in common]); vm = np.array([np.mean(V[s]) for s in common])
        kd = np.array([K[s][1] - K[s][0] for s in common]); vd = np.array([V[s][1] - V[s][0] for s in common])
        print(f"{arm:28s} {reg:3s} | {out[0][0]:7.2f} {out[0][1]:6.3f} {out[0][2]:6.3f} | {out[1][0]:7.2f} {out[1][1]:6.4f} {out[1][2]:6.4f} |"
              f"   {np.corrcoef(km, vm)[0, 1]:+.2f}         {np.corrcoef(kd, vd)[0, 1]:+.2f}       {len(common)}")

roi = read_roi()
rows = []
for (arm, sub, ses), feat in sorted(load_features().items()):
    row = dict(arm=arm, subject=sub, session=ses, peak=feat["peak"], tail=feat["tail"], fp=feat["fp"], auc=feat["auc"],
               peak_tail=feat["peak"] / feat["tail"] if feat["tail"] > 0 else np.nan)
    for reg in ("GM", "WM"):
        for par in ("Ktrans", "vp"):
            row[f"{par}_{reg}"] = roi.get((arm, sub, ses, reg, par), np.nan)
    rows.append(row)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "session_features.csv", "w", newline="") as h:
    w = csv.DictWriter(h, list(rows[0])); w.writeheader(); w.writerows(rows)
S = {(r["arm"], r["subject"], r["session"]): r for r in rows}

print("\n2. AIF features per arm (session medians): peak, tail (mM), peak/tail, AUC (mM min)")
for arm in ARMS:
    rr = [r for r in rows if r["arm"] == arm]
    q = lambda k: np.nanmedian([r[k] for r in rr])  # noqa: E731
    print(f"{arm:28s} peak {q('peak'):5.2f} tail {q('tail'):5.3f} peak/tail {q('peak_tail'):5.1f} AUC {q('auc'):5.2f}  "
          f"K_GM {1e3 * q('Ktrans_GM'):.3f} vp_GM {q('vp_GM'):.4f}")

print("\n3. Arm vs reference, same session: dlog = log(arm/ref); regression of dlog K and dlog vp on AIF changes;"
      " visit-to-visit r of the Ktrans shift")
L = lambda v: math.log(v) if v and v > 0 else np.nan  # noqa: E731
sp = same_protocol_pairs()
for arm in ARMS[1:]:
    ks = [k for k in S if k[0] == arm and (REF, k[1], k[2]) in S]

    def dl(key):
        return np.array([L(S[k][key]) - L(S[(REF, k[1], k[2])][key]) for k in ks])
    dK, dV, dT, dPT = dl("Ktrans_GM"), dl("vp_GM"), dl("tail"), dl("peak_tail")
    ok = np.isfinite(dK) & np.isfinite(dV) & np.isfinite(dT) & np.isfinite(dPT)
    X = np.c_[np.ones(ok.sum()), dT[ok], dPT[ok]]
    bK = np.linalg.lstsq(X, dK[ok], rcond=None)[0]; bV = np.linalg.lstsq(X, dV[ok], rcond=None)[0]
    r2 = lambda y, b: 1 - np.var(y - X @ b) / np.var(y)  # noqa: E731
    s1, s2 = [], []
    for p in sp:
        f = lambda ses: L(roi.get((arm, p["subject"], ses, "GM", "Ktrans"))) - L(roi.get((REF, p["subject"], ses, "GM", "Ktrans")))  # noqa: E731
        a, b = f(p["session_a"]), f(p["session_b"])
        if np.isfinite(a) and np.isfinite(b):
            s1.append(a); s2.append(b)
    print(f"{arm:28s} n={ok.sum():3d} med dlogK {np.median(dK[ok]):+.2f} dlogvp {np.median(dV[ok]):+.2f} | r(dK,dvp) {np.corrcoef(dK[ok], dV[ok])[0, 1]:+.2f} | "
          f"dK = {bK[1]:+.2f} dTail {bK[2]:+.2f} dPeak/Tail (R2 {r2(dK[ok], bK):.2f}) | dvp = {bV[1]:+.2f} dTail {bV[2]:+.2f} dPeak/Tail "
          f"(R2 {r2(dV[ok], bV):.2f}) | visit r of dlogK {np.corrcoef(s1, s2)[0, 1]:+.2f}")

print("\n4. Raw sessions per arm: r(log K, log vp); GM/WM ratios; r(GM, WM); age association (report)")
for arm in ARMS:
    ks = sorted({(s, e) for (a, s, e, g, p) in roi if a == arm})
    v = {par + reg: np.array([L(roi.get((arm, s, e, reg, par))) for s, e in ks]) for par in ("Ktrans", "vp") for reg in ("GM", "WM")}
    ok = np.all([np.isfinite(x) for x in v.values()], axis=0)
    c = lambda a, b: np.corrcoef(v[a][ok], v[b][ok])[0, 1]  # noqa: E731
    print(f"  {arm:28s} n={ok.sum()} r(K,vp) GM {c('KtransGM', 'vpGM'):+.2f} WM {c('KtransWM', 'vpWM'):+.2f} | "
          f"vp GM/WM {np.exp(np.median(v['vpGM'][ok] - v['vpWM'][ok])):.2f} K GM/WM {np.exp(np.median(v['KtransGM'][ok] - v['KtransWM'][ok])):.2f} | "
          f"r(GM,WM) K {c('KtransGM', 'KtransWM'):+.2f} vp {c('vpGM', 'vpWM'):+.2f}")
for r in csv.DictReader(open(REPORT / "metrics.csv")):
    if r["pair_class"] == "same_protocol" and r["model"] == "patlak" and r["region"] == "GM":
        print(f"  {r['arm']:28s} {r['parameter']:6s} rho_age {float(r['rho_age']):+.2f}  ICC {float(r['ICC_2_1']):.2f}")
