#!/usr/bin/env python3
"""AutoAIF masks for soft test-retest arms: run AutoAIF's own inference over a session list.

Glue only: for every session and ROI method this calls AutoAIF ``main_vif.py --mode inference``
on the base run's motion-corrected series (``desc-hmc_DCE``, the same input DCEPrep gives
AutoAIF) and writes its outputs to ``<out>/<method>/sub-*/ses-*/dce/``:

    <prefix>_desc-hmc_DCE_mask.nii           the AIF ROI (what the arm uses)
    <prefix>_desc-hmc_DCE_float_mask.nii     the network's mask map
    <prefix>_desc-hmc_DCE_steady_state.json  predicted baseline end, 0-based native frame

Then ``run_softretest_derive_arm.py --mask-root <out>/<method> --mask-pattern
'dce/*_desc-hmc_DCE_mask.nii'`` (plus ``--steady-state-pattern
'dce/*_desc-hmc_DCE_steady_state.json' --baseline-offset 1`` for the baseline arm).

    run_autoaif_masks.py --autoaif ~/Code/AutoAIF-steady_state \\
        --python ~/Code/AutoAIF-steady_state/.venv/bin/python \\
        --weights /media/network_mriphysics/USC-PPG/AI_training/weights/cosine_swa/model_weight_huber1_swa.weights.h5 \\
        --base-run <BIDS>/derivatives/dceprep-multihance_fix \\
        --sessions <SOFT>/soft/lists/smoke_pairs.txt \\
        --method top20 --method square --method square_fitness \\
        --out <SOFT>/autoaif/ss-swa
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

import softretest_study as ss  # noqa: E402

DYNAMIC = "dce/*_desc-hmc_DCE.nii.gz"
COLUMNS = ("subject", "session", "method", "status", "detail", "duration_sec")


def git(path: Path, *args: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--autoaif", type=Path, required=True, help="AutoAIF checkout (main_vif.py).")
    parser.add_argument("--python", type=Path, required=True, help="Python with AutoAIF's requirements (TensorFlow).")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--sessions", required=True, help="file.txt or case_lists.json:<list>")
    parser.add_argument("--method", action="append", required=True, help="AutoAIF --roi_method; repeatable.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true", help="Run from an AutoAIF checkout with uncommitted changes.")
    args = parser.parse_args()

    revision = git(args.autoaif, "rev-parse", "--short", "HEAD")
    dirty = git(args.autoaif, "status", "--porcelain", "--untracked-files=no")
    if dirty and not args.allow_dirty:
        parser.error(f"AutoAIF checkout has uncommitted changes:\n{dirty}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "autoaif_manifest.tsv"
    done = {}
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as handle:
            done = {(r["subject"], r["session"], r["method"]): r for r in csv.DictReader(handle, delimiter="\t")}

    for subject, session in ss.read_session_list(args.sessions):
        inputs = sorted((args.base_run / subject / session).glob(DYNAMIC))
        for method in args.method:
            key = (subject, session, method)
            if args.skip_existing and done.get(key, {}).get("status") == "ok":
                continue
            target = out / method / subject / session / "dce"
            started = time.monotonic()
            if len(inputs) != 1:
                status, detail = "skipped", f"{len(inputs)} files match {DYNAMIC}"
            else:
                target.mkdir(parents=True, exist_ok=True)
                command = [
                    str(args.python), str(args.autoaif / "main_vif.py"), "--mode", "inference",
                    "--input_path", str(inputs[0]), "--save_output_path", str(target),
                    "--model_weight_path", str(args.weights), "--roi_method", method, "--save_image", "0",
                ]
                with open(target / "autoaif.log", "w", encoding="utf-8") as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=args.autoaif).returncode
                masks = list(target.glob("*_desc-hmc_DCE_mask.nii"))
                status = "ok" if code == 0 and len(masks) == 1 else "failed"
                detail = "" if status == "ok" else f"exit {code}; see autoaif.log"
            done[key] = {"subject": subject, "session": session, "method": method, "status": status,
                         "detail": detail, "duration_sec": f"{time.monotonic() - started:.1f}"}
            print(f"{subject} {session} {method}: {status} {detail}", flush=True)
            with open(manifest, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, COLUMNS, delimiter="\t")
                writer.writeheader()
                writer.writerows(done[k] for k in sorted(done))

    weights = args.weights.resolve()
    (out / "provenance.json").write_text(json.dumps({
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "autoaif": {"path": str(args.autoaif.resolve()), "branch": git(args.autoaif, "rev-parse", "--abbrev-ref", "HEAD"),
                    "commit": revision, "dirty": bool(dirty)},
        "weights": {"path": str(weights), "bytes": weights.stat().st_size,
                    "mtime": datetime.fromtimestamp(weights.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")},
        "base_run": str(args.base_run.resolve()), "input_pattern": DYNAMIC, "methods": args.method,
        "rocketship": git(REPO_ROOT, "rev-parse", "--short", "HEAD"),
        "status_counts": {s: sum(1 for r in done.values() if r["status"] == s) for s in ("ok", "failed", "skipped")},
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
