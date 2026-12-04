"""Vessel probe: in voxels that are mostly blood, true Ktrans = 0, so the fitted Ktrans/vp (rho, 1/min)
reads the AIF's shape error through that voxel.

Probe voxels: the top 0.3% of the reference arm's vp map inside the brain mask, minus every arm's
AIF mask; the same voxels for every arm of a session. Writes <OUT>/vessel_probe.csv.

    python vessel_probe.py [workers]
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, INPUTS, OUT, ROOT  # noqa: E402


def load(p):
    return np.asanyarray(nib.load(p).dataobj).astype(np.float64)


def one(key):
    sub, ses = key
    try:
        vp_ref = load(next((ROOT / "fits" / ARMS[0] / sub / ses).glob("*_patlak_fit_vp.nii*")))
        brain = load(next((ROOT / "inputs" / ARMS[0] / sub / ses / "anat").glob("*_desc-brain_mask.nii*"))) > 0
        excl = np.zeros_like(brain)
        for a in set(INPUTS.values()):
            m = next((ROOT / "inputs" / a / sub / ses / "dce").glob("*_label-AIF_mask.nii*"), None)
            if m is not None:
                excl |= load(m) > 0
        cand = brain & ~excl & np.isfinite(vp_ref) & (vp_ref > 0)
        probe = cand & (vp_ref >= np.percentile(vp_ref[cand], 99.7))
        rows = []
        for a in ARMS:
            d = ROOT / "fits" / a / sub / ses
            K = load(next(d.glob("*_patlak_fit_Ktrans.nii*"))); V = load(next(d.glob("*_patlak_fit_vp.nii*")))
            k, v = np.nanmedian(K[probe]), np.nanmedian(V[probe])
            rows.append(dict(subject=sub, session=ses, arm=a, n_probe=int(probe.sum()), K_probe=k, vp_probe=v, rho=k / v))
        return rows
    except (StopIteration, ValueError, OSError):  # session without fits in every arm
        return []


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    keys = [tuple(line.strip().split("/")) for line in open(ROOT / "soft/lists/merged_pairs.txt")
            if line.strip() and not line.startswith("#")]
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for rows in ex.map(one, keys, chunksize=4):
            out.extend(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "vessel_probe.csv", "w", newline="") as h:
        w = csv.DictWriter(h, list(out[0])); w.writeheader(); w.writerows(out)
    print(len(out), "rows (tissue GM K/vp is about 0.046 /min for scale)")
    for a in ARMS:
        r = np.array([x["rho"] for x in out if x["arm"] == a]); vp = np.array([x["vp_probe"] for x in out if x["arm"] == a])
        print(f"{a:28s} n={r.size} probe vp median {np.median(vp):.3f} | rho (1/min) median {np.median(r):+.4f} "
              f"IQR [{np.percentile(r, 25):+.4f}, {np.percentile(r, 75):+.4f}] robust SD {1.4826 * np.median(np.abs(r - np.median(r))):.4f}")
