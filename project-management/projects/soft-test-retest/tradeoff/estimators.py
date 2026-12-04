"""How the regional estimator couples Ktrans and vp (needs extract_aif.py, and the no-floor tables
from `run_softretest.py collect --ktrans-floor none` in TABLES_NOFLOOR).

1. DCEPrep Ktrans floor: the regional vp is the median over voxels with Ktrans > 1e-5. Kept
   fraction per session (GM) and its correlation with vp and log Ktrans.
2. Same pairs, protocol-centred, 3 robust-SD pair outliers dropped: ICC of vp and Ktrans from the
   voxel median with the floor, the voxel median without it, and a Patlak fit of the region's mean
   curve; on a log and a linear scale.
3. Heavy tail of vp: share of the within-subject vp variance carried by the top 5 pairs, and whether
   the visit change in log vp follows the AIF first-pass change.

    python estimators.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, TABLES, TABLES_NOFLOOR, icc21, load_features, paired_log, read_roi, same_protocol_pairs  # noqa: E402

print("1. kept fraction (GM voxels passing the Ktrans floor)")
d = {}
for r in csv.DictReader(open(TABLES / "roi_medians.csv")):
    if r["model"] != "patlak" or r["region"] != "GM" or r["value"] in ("", "nan") or not r["n_finite"] or float(r["n_finite"]) == 0:
        continue
    d.setdefault(r["pipeline"], {}).setdefault((r["subject"], r["session"]), {})[r["parameter"]] = (
        float(r["value"]), float(r["n_used"]) / float(r["n_finite"]))
for arm in ARMS:
    s = [v for v in d[arm].values() if "vp" in v and "Ktrans" in v]
    kf = np.array([v["vp"][1] for v in s]); vp = np.array([v["vp"][0] for v in s]); K = np.array([v["Ktrans"][0] for v in s])
    print(f"{arm:28s} kept fraction median {np.median(kf):.2f} [p10 {np.percentile(kf, 10):.2f}, p90 {np.percentile(kf, 90):.2f}]  "
          f"r(kept, vp) {np.corrcoef(kf, vp)[0, 1]:+.2f}  r(kept, log K) {np.corrcoef(kf, np.log(K))[0, 1]:+.2f}  (n {len(s)})")

F = load_features()
pairs = same_protocol_pairs()
T_floor, T_all = read_roi(TABLES / "roi_medians.csv"), read_roi(TABLES_NOFLOOR / "roi_medians.csv")


def icc_n(get, log):
    a, b = paired_log(pairs, lambda s, e: (lambda v: v if v is not None and v > 0 else None)(get(s, e)), outlier_z=3, log=log)
    return icc21(a, b), len(a)


for log in (True, False):
    print(f"\n2. ICC by regional estimator, {'log' if log else 'linear'} scale")
    print(f"{'arm':28s} reg | vp: floor  all-vox  mean-curve | K: floor  mean-curve")
    for reg in ("GM", "WM"):
        for arm in ARMS:
            v1 = icc_n(lambda s, e: T_floor.get((arm, s, e, reg, "vp")), log)
            v2 = icc_n(lambda s, e: T_all.get((arm, s, e, reg, "vp")), log)
            v3 = icc_n(lambda s, e: F.get((arm, s, e), {}).get(f"vp_{reg}"), log)
            k1 = icc_n(lambda s, e: T_floor.get((arm, s, e, reg, "Ktrans")), log)
            k3 = icc_n(lambda s, e: F.get((arm, s, e), {}).get(f"K_{reg}"), log)
            print(f"{arm:28s} {reg}  |   {v1[0]:5.2f}   {v2[0]:5.2f}    {v3[0]:5.2f}     |   {k1[0]:5.2f}   {k3[0]:5.2f}   (n {v1[1]}/{v3[1]})")

print("\n3. heavy tail of GM vp")
print(f"{'arm':28s} top-5 share of sum(dvp^2) | r(|dlog vp|, |dlog AIF fp|) r(|dlog vp|, |dlog AIF tail|) | r(dlog vp, -dlog fp) | max vp_GM")
for arm in ARMS:
    dv, dfp, dt, dlv, vmax = [], [], [], [], []
    for p in pairs:
        ka, kb = (arm, p["subject"], p["session_a"]), (arm, p["subject"], p["session_b"])
        va, vb = T_floor.get(ka + ("GM", "vp")), T_floor.get(kb + ("GM", "vp"))
        if va and vb and va > 0 and vb > 0 and ka in F and kb in F:
            dv.append(vb - va); dlv.append(np.log(vb / va)); vmax.append(max(va, vb))
            dfp.append(np.log(F[kb]["fp"] / F[ka]["fp"])); dt.append(np.log(F[kb]["tail"] / F[ka]["tail"]))
    dv, dlv, dfp, dt = map(np.array, (dv, dlv, dfp, dt))
    sq = np.sort(dv ** 2)[::-1]
    print(f"{arm:28s} {sq[:5].sum() / sq.sum():.2f} (n {len(dv)})              | {np.corrcoef(np.abs(dlv), np.abs(dfp))[0, 1]:+.2f}  "
          f"{np.corrcoef(np.abs(dlv), np.abs(dt))[0, 1]:+.2f}  | {np.corrcoef(dlv, -dfp)[0, 1]:+.2f} | {max(vmax):.3f}")
