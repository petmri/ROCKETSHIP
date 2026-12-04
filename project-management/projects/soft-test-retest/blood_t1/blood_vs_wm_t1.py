"""Does the measured blood T1 track white-matter T1 (a whole-map VFA scale error, e.g. B1)?
Per protocol: across sessions and visit to visit. Uses the arm's inputs (T1 map, GM/WM masks) and
the Stage-A blood T1 of its fits.

    python blood_vs_wm_t1.py [<arm>]      (default ss-square_fitness-baseline; root SOFTRETEST_ROOT)
"""
import csv
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

root = Path(os.environ.get("SOFTRETEST_ROOT", "/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/rocketship-softretest"))
arm = sys.argv[1] if len(sys.argv) > 1 else "ss-square_fitness-baseline"
pairs = [p for p in csv.DictReader(open(root / "soft" / "pairs_merged.tsv"), delimiter="\t") if p["pair_class"] == "same_protocol"]
proto = {}
for r in csv.DictReader(open(root / "soft" / "session_table_merged.tsv"), delimiter="\t"):
    proto[(r["subject"], r["session"])] = r["protocol"]
S = {}
for f in sorted((root / "fits" / arm).glob("sub-*/ses-*/dce_pipeline_run.json")):
    A = json.load(open(f))["stages"]["A"]
    sub, ses = f.parent.parent.name, f.parent.name
    inp = root / "inputs" / arm / sub / ses / "anat"
    t1 = np.asanyarray(nib.load(next(inp.glob("*_space-DCEref_T1map.nii*"))).dataobj).astype(float)
    sc = 1000 if np.nanmedian(t1[t1 > 0]) < 20 else 1
    out = dict(blood=A["blood_t1_median_ms"])
    for lab in ("WM", "GM"):
        m = np.asanyarray(nib.load(next(inp.glob(f"*_label-{lab}_mask.nii*"))).dataobj) > 0
        v = t1[m & np.isfinite(t1) & (t1 > 0)] * sc
        out[lab] = float(np.median(v))
    S[(sub, ses)] = out
print(f"{arm}: {len(S)} sessions")
for p_ in ("SIE16", "GE10"):
    keys = [k for k in S if proto.get(k) == p_]
    b = np.log([S[k]["blood"] for k in keys]); w = np.log([S[k]["WM"] for k in keys]); g = np.log([S[k]["GM"] for k in keys])
    print(f" {p_}: n={len(keys)} WM T1 median p25/50/75 = {np.exp(np.percentile(w,[25,50,75])).round(0)}  "
          f"across sessions r(log blood, log WM)={np.corrcoef(b,w)[0,1]:+.2f}  r(log blood, log GM)={np.corrcoef(b,g)[0,1]:+.2f}")
    db, dw = [], []
    for p in pairs:
        if p["protocol_a"] != p_: continue
        a, c = S.get((p["subject"], p["session_a"])), S.get((p["subject"], p["session_b"]))
        if a and c:
            db.append(np.log(c["blood"] / a["blood"])); dw.append(np.log(c["WM"] / a["WM"]))
    db, dw = np.array(db), np.array(dw)
    k = np.polyfit(dw, db, 1)[0]
    print(f"   pairs n={len(db)}: visit CV blood {100*np.sqrt(np.mean(db**2)/2):.1f}%  WM {100*np.sqrt(np.mean(dw**2)/2):.1f}%  "
          f"r(dlog blood, dlog WM)={np.corrcoef(db,dw)[0,1]:+.2f} slope={k:+.2f}  "
          f"blood CV after WM referencing {100*np.sqrt(np.mean((db-dw)**2)/2):.1f}%")
