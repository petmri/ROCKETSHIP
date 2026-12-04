"""Re-run ROCKETSHIP Stage A+B (no voxel fits) for every fitted session of the experiment 38 arms.

Uses each fit's own run_config.json, so the AIF is exactly the one the fit used. Saves, per
session, <SOFTRETEST_TRADEOFF_AIF>/<arm>/<sub>_<ses>.npz with the plasma AIF (Cp_use, fitted;
CpROI, raw), the timer, the blood T1 and the GM and WM mean tissue concentration curves.
Existing files are skipped. About 4 s per session.

    python extract_aif.py [workers] [arm ...]      (default: 8 workers, every arm)
"""
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AIF_DIR, ARMS, ROOT  # noqa: E402  (also puts ROCKETSHIP python/ on the path)


def one(job):
    arm, cfg_path = job
    import warnings
    warnings.filterwarnings("ignore")
    import nibabel as nib
    from dce_pipeline import DcePipelineConfig, _run_stage_a_real, _run_stage_b_real
    cfg_path = Path(cfg_path)
    target = AIF_DIR / arm / f"{cfg_path.parent.parent.name}_{cfg_path.parent.name}.npz"
    if target.exists():
        return "skip"
    data = json.loads(cfg_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        data["output_dir"] = tmp
        data.setdefault("stage_overrides", {})["save_aif_figure"] = False
        cfg = DcePipelineConfig.from_dict(data, base_dir=cfg_path.parent)
        try:
            a = _run_stage_a_real(cfg)
            b = _run_stage_b_real(cfg, a)
        except Exception as e:  # report and continue: one bad session must not stop the sweep
            return f"fail {cfg_path.parent}: {e}"[:160]
    arr = b["arrays"]
    ct = np.asarray(arr["Ct"], dtype=np.float64)
    idx = np.asarray(arr["tumind"]).astype(int).ravel()
    tissue = {}
    anat = Path(data["subject_tp_path"]) / "anat"
    for lab in ("GM", "WM"):
        m = np.asanyarray(nib.load(next(anat.glob(f"*_label-{lab}_mask.nii*"))).dataobj).reshape(-1, order="F") > 0
        sel = m[idx]
        tissue[f"ct_{lab}"] = np.nanmean(ct[:, sel], axis=1) if sel.any() else np.full(ct.shape[0], np.nan)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, CpROI=arr["CpROI"], Cp_use=arr["Cp_use"], timer=arr["timer"],
             blood_t1_ms=a.get("blood_t1_median_ms"), n_aif=a.get("blood_t1_voxel_count"), **tissue)
    return "ok"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    arms = sys.argv[2:] or ARMS
    jobs = [(arm, str(p)) for arm in arms for p in sorted((ROOT / "fits" / arm).glob("sub-*/ses-*/run_config.json"))]
    t0 = time.time()
    counts = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(one, jobs, chunksize=4):
            kind = r.split()[0]
            counts[kind] = counts.get(kind, 0) + 1
            if kind == "fail":
                print(r, flush=True)
    print(counts, f"{time.time() - t0:.0f} s")
