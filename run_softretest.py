#!/usr/bin/env python3
"""Soft (longitudinal) test-retest: pair sessions, collect ROI medians per arm, analyse.

    # 1. pairs from a session table (subject, session, days, site, protocol, age, relaxivity)
    run_softretest.py pairs --sessions-table soft/session_table.tsv --prereg <prereg.json> \\
        --eligible <case_lists.json>:analyzable --out soft/pairs.tsv

    # 2. one tidy table of ROI medians; repeat --arm name=<fits root>=<arm inputs root>.
    #    Medians use DCEPrep's rule: voxels with Ktrans above 1e-5 /min (--ktrans-floor none: all)
    run_softretest.py collect --out soft/tables \\
        --arm autoaif-top20=fits/autoaif-top20=inputs/autoaif-top20

    # 3. the analysis: development subjects while choosing arms; held_out once, at the end
    run_softretest.py analyse --mode development --tables soft/tables --pairs soft/pairs.tsv \\
        --prereg <prereg.json> --out soft/reports/<date>

    # code check on generated data with known answers
    run_softretest.py selfcheck

Plan: project-management/projects/soft-test-retest/soft_test_retest.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import softretest_study as ss  # noqa: E402
import testretest_study as ts  # noqa: E402
import version  # noqa: E402

DEFAULT_PREREG = REPO_ROOT / "project-management/projects/soft-test-retest/prereg.json"
SOFT_REGIONS = {
    "WM": "anat/*_space-DCEref_label-WM_mask.nii*",
    "GM": "anat/*_space-DCEref_label-GM_mask.nii*",
}
SOFT_FIT_ROI = "anat/*_space-DCEref_desc-brain_mask.nii*"


def cmd_pairs(args: argparse.Namespace) -> int:
    prereg = ts.load_prereg(args.prereg)
    used: List[str] = []
    rule = {k: ss.decision(prereg, f"pairing.{k}", "development", used)
            for k in ("min_years", "max_years", "allow_relaxivity_change")}
    sessions = ss.read_tsv(args.sessions_table)
    eligible = ss.read_session_list(args.eligible) if args.eligible else None
    pairs, log = ss.build_pairs(sessions, eligible=eligible, **rule)
    fraction = ss.decision(prereg, "split.development_fraction", "development", used)
    seed = ss.decision(prereg, "split.seed", "development", used)
    ss.assign_split(pairs, float(fraction), int(seed))
    ss.write_tsv(args.out, pairs, ss.PAIR_COLUMNS)
    ss.write_tsv(args.out.with_name(args.out.stem + "_log.tsv"), log, ("subject", "pair_class", "reason"))
    counts: Dict[str, int] = {}
    for pair in pairs:
        key = f"{pair['pair_class']}/{pair['split']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"pairs": counts, "placeholders": used}, indent=1))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    rows: List[Dict[str, Any]] = []
    qc: List[Dict[str, Any]] = []
    problems: List[str] = []
    for spec in args.arm:
        name, fit_root, inputs_root = spec.split("=", 2)
        r, q, p = ts.collect_arm(
            Path(fit_root), Path(inputs_root), pipeline=name, rater="auto",
            regions=SOFT_REGIONS, fit_roi=SOFT_FIT_ROI, model_parameters={"patlak": ("Ktrans", "vp")},
            ktrans_floor=args.ktrans_floor,
        )
        rows += r
        qc += q
        problems += p
        print(f"{name}: {len({(x['subject'], x['session']) for x in r})} sessions, {len(p)} problems")
    args.out.mkdir(parents=True, exist_ok=True)
    ts.write_table(args.out / "roi_medians.csv", rows, ts.TABLE_COLUMNS)
    ts.write_table(args.out / "session_qc.csv", qc, ts.SESSION_QC_COLUMNS)
    (args.out / "collect_problems.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
    (args.out / "provenance.json").write_text(json.dumps({
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rocketship": version.build_identity(), "arms": args.arm,
        "value_rule": ("median of all finite region voxels" if args.ktrans_floor is None else
                       f"median of region voxels with Ktrans > {args.ktrans_floor:g} (DCEPrep rule); "
                       "vp over the same voxels"),
        "ktrans_floor": args.ktrans_floor,
    }, indent=2) + "\n", encoding="utf-8")
    return 0


def ktrans_floor(text: str) -> Optional[float]:
    return None if text.lower() in ("none", "off") else float(text)


def threshold_or_off(text: str) -> Any:
    return ts.NOT_APPLIED if text.lower() in ("none", "off", ts.NOT_APPLIED) else float(text)


def cmd_analyse(args: argparse.Namespace) -> int:
    prereg = ts.load_prereg(args.prereg)
    if args.mode == "held_out":
        ss.require_held_out(prereg)
    used: List[str] = []
    notes_extra: List[str] = []
    pairs = ss.read_tsv(args.pairs)
    if not ss.decision(prereg, "pairing.allow_cross_site_protocol_change", args.mode, used):
        pairs, changed = ss.drop_protocol_changes(pairs)
        notes_extra.append(f"cross_site pairs whose protocol changed are dropped: {len(changed)} in the pair table")
    if args.mode == "synthetic":
        rows = ss.synthetic_rows(pairs, {"reference": 0.6, "better": 0.3, "worse": 0.9}, seed=1)
        reference = "reference"
        qc: List[Dict[str, Any]] = []
    else:
        if args.mode != "pooled":
            pairs = [p for p in pairs if p["split"] == args.mode]
        rows = ts.read_roi_table(args.tables / "roi_medians.csv")
        floor = ss.decision(prereg, "regional_value.ktrans_floor", args.mode, used)
        provenance_path = args.tables / "provenance.json"
        collected = json.loads(provenance_path.read_text(encoding="utf-8")).get("ktrans_floor") if provenance_path.exists() else None
        if floor is not None and collected != floor:
            message = f"tables were collected with ktrans_floor {collected}, the pre-registration says {floor}"
            if args.mode == "held_out":
                raise SystemExit(message)
            notes_extra.append("WARNING: " + message)
        qc = ts.read_table(args.tables / "session_qc.csv", numeric=("max_displacement_mm", "aif_fit_r2_adj"))
        reference = ss.decision(prereg, "reference_arm", args.mode, used) or args.reference_arm
        if not reference:
            raise SystemExit("no reference arm: set reference_arm in the pre-registration or pass --reference-arm")
    thresholds = {k: ss.decision(prereg, f"exclusions.{k}", args.mode, used)
                  for k in ("max_displacement_mm", "min_aif_fit_r2_adj", "min_qof_reliable_fraction")}
    pooled_options = ("max_displacement_mm", "min_aif_r2", "harmonise", "outlier_z", "icc")
    if args.mode != "pooled" and any(getattr(args, k) is not None for k in pooled_options):
        raise SystemExit("--max-displacement-mm, --min-aif-r2, --harmonise, --outlier-z and --icc are for --mode pooled only")
    if args.mode == "pooled":
        if args.max_displacement_mm is not None:
            thresholds["max_displacement_mm"] = args.max_displacement_mm
        if args.min_aif_r2 is not None:
            thresholds["min_aif_fit_r2_adj"] = args.min_aif_r2
        notes_extra.append("exclusions: " + ", ".join(f"{k} {v}" for k, v in thresholds.items()))
    rows, exclusions = ts.apply_exclusions(rows, qc, thresholds)
    analysed = {(p["subject"], s) for p in pairs for s in (p["session_a"], p["session_b"])}
    rows = [r for r in rows if (r["subject"], r["session"]) in analysed]
    extra_tables: Dict[str, Any] = {}
    extra_sections: List[str] = []
    if args.mode == "pooled" and (args.harmonise or "none") == "combat":
        if not (args.sessions_table and args.participants):
            raise SystemExit("--harmonise combat needs --sessions-table and --participants (for site, age and sex)")
        covariates = ss.session_covariates(ss.read_tsv(args.sessions_table), ss.read_tsv(args.participants))
        if args.outlier_refit:
            if args.outlier_z is None:
                raise SystemExit("--outlier-refit needs --outlier-z")
            # A failed fit can sit hundreds of times above the rest; inside the ComBat fit it
            # distorts its site's location and scale. Flag outliers on a first fit, then fit
            # again without those session values (the session's other region goes with it).
            first, _, _ = ss.combat_harmonise(rows, covariates, batch=args.combat_batch)
            _, flagged = ss.remove_outliers(first, args.outlier_z)
            drop = {(o["subject"], o["session"], o["pipeline"], o["model"], o["parameter"]) for o in flagged}
            rows = [r for r in rows if (r["subject"], r["session"], r["pipeline"], r["model"], r["parameter"]) not in drop]
            notes_extra.append(f"outlier refit: {len(flagged)} values flagged on a first ComBat fit; ComBat refitted without "
                               f"{len(drop)} session-parameter sets")
        rows, combat_dropped, estimates = ss.combat_harmonise(rows, covariates, batch=args.combat_batch)
        extra_tables["combat_dropped.csv"] = (combat_dropped, ("subject", "session", "pipeline", "model", "parameter", "reason"))
        extra_tables["combat_estimates.csv"] = (estimates, ("pipeline", "model", "parameter", "region", "batch",
                                                            "n_sessions", "gamma_star", "delta_star"))
        reasons: Dict[str, int] = {}
        for d in combat_dropped:
            reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        notes_extra.append(f"ComBat (neuroCombat, parametric EB, batch = {args.combat_batch}, covariates age and sex, "
                           f"log shift 0.1 in 1e-3/min and %): session values left out: {reasons or 'none'}")
    if args.mode == "pooled" and args.outlier_z is not None:
        rows, outliers = ss.remove_outliers(rows, args.outlier_z)
        extra_tables["outliers.csv"] = (outliers, ("subject", "session", "pipeline", "model", "region", "parameter",
                                                   "value", "z", "mean", "sd"))
        counts: Dict[Tuple[str, str, str], int] = {}
        for o in outliers:
            key = (o["pipeline"], o["region"], o["parameter"])
            counts[key] = counts.get(key, 0) + 1
        extra_sections += [f"## Outliers removed (|z| >= {args.outlier_z:g}): {len(outliers)}", "",
                           ts._markdown_table([{"arm": a, "region": r, "parameter": q, "sessions": n}
                                               for (a, r, q), n in sorted(counts.items())],
                                              ("arm", "region", "parameter", "sessions"))]
        notes_extra.append(f"outlier filter: |z| >= {args.outlier_z:g} per arm, region and parameter, after harmonisation")
    confidence = float(ss.decision(prereg, "confidence", args.mode, used))
    icc = args.icc if args.mode == "pooled" and args.icc else ss.decision(prereg, "icc", args.mode, used)
    better_arm = {k: ts._lookup(prereg, f"better_arm.{k}") for k in ("icc_diff_margin", "rho_age_diff_margin")}
    results = ss.analyse(
        rows, pairs, reference_arm=reference, confidence=confidence, n_boot=args.n_boot,
        seed=int(ts._lookup(prereg, "bootstrap.seed") or 0),
        primary_endpoint={**(ts._lookup(prereg, "primary_endpoint") or {})},
        icc=icc, better_arm=better_arm,
    )
    results["icc_breakdown"] = ss.icc_breakdown(
        results["pairs"], pairs, confidence=confidence, n_boot=args.n_boot,
        seed=int(ts._lookup(prereg, "bootstrap.seed") or 0))
    below = ts._lookup(prereg, "regional_value.report_kept_fraction_below")
    low_kept = ss.low_kept_fraction([r for r in rows if (r["subject"], r["session"]) in analysed], float(below)) if below is not None else []
    notes = [f"mode: {args.mode}; reference arm: {reference}; {len(pairs)} pairs offered",
             f"ROCKETSHIP {version.build_identity().get('git_revision')}"]
    notes += [f"ICC for the flattening guard: {icc}", *notes_extra]
    notes += [f"placeholder (undecided in the pre-registration): {u}" for u in used]
    path = ss.write_report(args.out, results, mode=args.mode, exclusions=exclusions, notes=notes,
                           low_kept=low_kept, low_kept_below=float(below) if below is not None else None,
                           extra_tables=extra_tables, extra_sections=extra_sections)
    print(f"report: {path}")
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    """Generated pairs with known noise per arm: the ordering must come out right."""
    sessions = []
    for i in range(240):
        protocol = "P1" if i % 2 else "P2"
        sessions += [
            {"subject": f"sub-{i:03d}", "session": "ses-01", "days": 0, "site": "S", "protocol": protocol, "age": 60 + i % 30, "relaxivity": 3.4},
            {"subject": f"sub-{i:03d}", "session": "ses-02", "days": 380, "site": "S", "protocol": protocol, "age": 61 + i % 30, "relaxivity": 3.4},
        ]
    pairs, _ = ss.build_pairs(sessions, min_years=0.25, max_years=3.0, allow_relaxivity_change=False)
    ss.assign_split(pairs, 0.5, 1)
    rows = ss.synthetic_rows(pairs, {"reference": 0.6, "better": 0.3, "worse": 0.9}, seed=2)
    results = ss.analyse(rows, pairs, reference_arm="reference", confidence=0.95, n_boot=500)
    by_arm = {c["arm"]: c for c in results["contrasts"]}
    failures = []
    if not by_arm["better"]["wSD2_diff_ci_high"] < 0:
        failures.append("better arm not detected as better")
    if not by_arm["worse"]["wSD2_diff_ci_low"] > 0:
        failures.append("worse arm not detected as worse")
    expected = 0.3**2 - 0.6**2
    if not by_arm["better"]["wSD2_diff_ci_low"] <= expected <= by_arm["better"]["wSD2_diff_ci_high"]:
        failures.append(f"better arm interval misses the true wSD^2 difference {expected:.3f}")
    print(json.dumps({a: {k: round(c[k], 4) for k in ("wSD2_diff", "wSD2_diff_ci_low", "wSD2_diff_ci_high")}
                      for a, c in by_arm.items()}, indent=1))
    print("selfcheck: " + ("FAILED: " + "; ".join(failures) if failures else "ok"))
    return 1 if failures else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pairs", help="Pair sessions and assign the development / held-out split.")
    p.add_argument("--sessions-table", type=Path, required=True)
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--eligible", help="Only these sessions: file.txt or case_lists.json:<list>.")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_pairs)

    c = sub.add_parser("collect", help="ROI medians of every arm into one table.")
    c.add_argument("--arm", action="append", required=True, help="name=<fits root>=<arm inputs root>; repeatable.")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--ktrans-floor", type=ktrans_floor, default=ts.DCEPREP_KTRANS_FLOOR,
                   help="Use only voxels with Ktrans above this (/min), for Ktrans and vp alike; "
                        "'none' for every finite voxel. Default: DCEPrep's rule (%(default)g).")
    c.set_defaults(func=cmd_collect)

    a = sub.add_parser("analyse", help="Repeatability per arm and contrasts with the reference arm.")
    a.add_argument("--mode", choices=ss.MODES, required=True)
    a.add_argument("--tables", type=Path, help="Folder written by collect (not needed for synthetic).")
    a.add_argument("--pairs", type=Path, required=True)
    a.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    a.add_argument("--reference-arm", help="Used only while the pre-registration leaves it undecided.")
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--out", type=Path, required=True)
    x = a.add_argument_group("pooled mode only (exploratory; the pre-registration gives the rest)")
    x.add_argument("--max-displacement-mm", type=threshold_or_off, help="Motion exclusion threshold, or 'none'.")
    x.add_argument("--min-aif-r2", type=threshold_or_off, help="AIF-fit adjusted R2 exclusion threshold, or 'none'.")
    x.add_argument("--harmonise", choices=("none", "combat"), help="Site harmonisation of session values.")
    x.add_argument("--combat-batch", default="site", choices=("site", "protocol"))
    x.add_argument("--sessions-table", type=Path, help="soft/session_table.tsv (site, protocol, age).")
    x.add_argument("--participants", type=Path, help="BIDS participants.tsv (sex).")
    x.add_argument("--outlier-z", type=float, help="Drop session values with |z| at or above this (the lab uses 3).")
    x.add_argument("--outlier-refit", action="store_true",
                   help="With --harmonise combat: flag outliers on a first ComBat fit, refit without them, then filter.")
    x.add_argument("--icc", choices=sorted(ss.ICC_KINDS), help="ICC kind for the contrasts' guard.")
    a.set_defaults(func=cmd_analyse)

    s = sub.add_parser("selfcheck", help="End-to-end check on generated data with known answers.")
    s.set_defaults(func=cmd_selfcheck)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
