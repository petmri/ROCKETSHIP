#!/usr/bin/env python3
"""Build one AIF arm of the soft test-retest: a base run's preprocessing plus any AIF mask.

Every arm is fitted from the same preprocessed files of a base DCEPrep run; only the AIF mask
(and, if given, the baseline end) changes. For each session this links the base run's files
and writes, via run_testretest_derive_rater.derive_from_mask:

    dce/<prefix>_label-AIF_mask.nii.gz     the arm's mask on the base run's grid
    dce/<prefix>_label-AIF_T1map.nii.gz    the T1 map inside it (what the fit reads)
    dce/<prefix>_label-AIF_T1map.json      SteadyStateEndTimeIndex, if a sidecar is given

The default dynamic series is the motion-corrected, unmasked ``desc-hmc_DCE``: every AIF
voxel has signal there, wherever the mask is. Masks come from ``--mask-root`` (default: the
base run) with ``--mask-pattern`` relative to ``<mask-root>/sub-*/ses-*``.

    # the standard AutoAIF mask of the base run
    run_softretest_derive_arm.py --arm autoaif-top20 \\
        --base-run <BIDS>/derivatives/dceprep-multihance_fix \\
        --mask-pattern 'dce/*_desc-AIFtopvoxels_mask.nii*' \\
        --sessions <AUTOAIF>/case_lists/case_lists.json:small \\
        --out <BIDS>/derivatives/rocketship-softretest/inputs/autoaif-top20

Plan: project-management/projects/soft-test-retest/soft_test_retest.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import softretest_study as ss  # noqa: E402
from run_testretest_derive_rater import _one, derive_from_mask  # noqa: E402

DYNAMIC = "dce/*_desc-hmc_DCE.nii.gz"  # not .nii*: DCEPrep also writes desc-hmc_DCE.nii.par
T1MAP = "anat/*_space-DCEref_T1map.nii*"
# what the fit and the ROI collection read; AIF files are written, never linked
LINKED = (
    DYNAMIC,
    T1MAP,
    "anat/*_space-DCEref_desc-brain_mask.nii*",
    "anat/*_space-DCEref_label-brain_mask.nii*",
    "anat/*_space-DCEref_label-WM_mask.nii*",
    "anat/*_space-DCEref_label-GM_mask.nii*",
    "anat/*_space-DCEref_label-CSF_mask.nii*",
    "anat/*_space-DCEref_desc-wmparc.nii*",
    "dce/*_desc-hmc_maxdisp.txt",
)
MANIFEST_COLUMNS = ("subject", "session", "status", "detail", "mask", "aif_voxels", "aif_voxels_t1_filled", "baseline_end")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, help="Arm name, recorded in ARM.md.")
    parser.add_argument("--base-run", type=Path, required=True, help="DCEPrep run with the preprocessing.")
    parser.add_argument("--mask-root", type=Path, help="Root holding the arm's masks (default: --base-run).")
    parser.add_argument("--mask-pattern", required=True, help="Glob for the AIF mask, relative to <mask-root>/sub-*/ses-*.")
    parser.add_argument("--steady-state-pattern", help="Glob for a JSON with SteadyStateEndTimeIndex, same root.")
    parser.add_argument("--baseline-offset", type=int, default=0, help="Added to SteadyStateEndTimeIndex (1 for 0-based sources).")
    parser.add_argument("--blood-t1-ms", type=float, help="Fill for AIF voxels without a valid T1 (only selects; the fit decides).")
    parser.add_argument("--dynamic-pattern", default=DYNAMIC, help=f"Series the AIF voxels must have signal in (default {DYNAMIC}).")
    parser.add_argument("--sessions", required=True, help="Session list: file.txt (sub-X/ses-Y lines) or case_lists.json:<list>.")
    parser.add_argument("--out", type=Path, required=True, help="Arm folder; must be outside --base-run.")
    args = parser.parse_args(argv)

    base_run = args.base_run.resolve()
    out = args.out.resolve()
    if out == base_run or base_run in out.parents:
        parser.error("--out must be outside --base-run")
    mask_root = (args.mask_root or args.base_run).resolve()
    linked = tuple(dict.fromkeys((args.dynamic_pattern, *LINKED[1:])))

    rows: List[Dict[str, Any]] = []
    for subject, session in ss.read_session_list(args.sessions):
        base_session = base_run / subject / session
        mask_session = mask_root / subject / session
        row: Dict[str, Any] = {"subject": subject, "session": session}
        mask_path = _one(mask_session, args.mask_pattern)
        if not base_session.is_dir():
            row.update(status="skipped", detail="session is not in the base run")
        elif mask_path is None:
            row.update(status="skipped", detail=f"no single mask matches {args.mask_pattern}")
        else:
            sidecar = _one(mask_session, args.steady_state_pattern) if args.steady_state_pattern else None
            if args.steady_state_pattern and sidecar is None:
                row.update(status="skipped", detail=f"no single sidecar matches {args.steady_state_pattern}")
            else:
                row = derive_from_mask(
                    mask_path, base_session, out / subject / session, blood_t1_ms=args.blood_t1_ms,
                    sidecar_path=sidecar, baseline_offset=args.baseline_offset,
                    dynamic_pattern=args.dynamic_pattern, linked=linked,
                )
                row["mask"] = str(mask_path)
        rows.append(row)
        print(f"{subject} {session}: {row['status']} {row.get('detail', '')}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "derive_manifest.tsv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, MANIFEST_COLUMNS, delimiter="\t", restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out / "ARM.md").write_text(
        f"# Soft test-retest arm: {args.arm}\n\n"
        f"Not a DCEPrep run. Preprocessing is linked from `{base_run}`; the dynamic series is "
        f"`{args.dynamic_pattern}`.\nAIF mask: `{mask_root}/sub-*/ses-*/{args.mask_pattern}`.\n"
        + (f"Baseline end: `{args.steady_state_pattern}` + {args.baseline_offset}.\n" if args.steady_state_pattern else
           "Baseline end: the fit's own detection.\n")
        + "Written by ROCKETSHIP run_softretest_derive_arm.py; per-session status in derive_manifest.tsv.\n",
        encoding="utf-8",
    )
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ("ok", "needs_dceprep", "skipped")}
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
