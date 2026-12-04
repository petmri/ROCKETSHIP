#!/usr/bin/env python3
"""Per-session blood-T1 and AIF-scale tables for the soft test-retest blood-T1 arms.

Each arm refits one AIF arm with a different blood T1 (or AIF amplitude) per session. The
values are written as `run_testretest_fits.py --session-overrides` tables, built from a fitted
"measured" arm (blood T1 taken from the AIF voxels of the T1 map, the default).

    # arms 1-6: blood T1 per session, from the measured arm's Stage-A records
    run_softretest_blood_t1.py tables --fits <fits>/ss-square_fitness-baseline \\
        --session-table soft/session_table_merged.tsv --pairs soft/pairs_merged.tsv \\
        --participants <raw>/participants.tsv --out soft/blood_t1

    # arm 7: AIF amplitude normalised to the protocol median of the late-tail level
    run_softretest_blood_t1.py scale --fits <fits>/sqfb-bt1-measured \\
        --session-table soft/session_table_merged.tsv --out soft/blood_t1

Arms (log T1 in ms, `x`; groups are DCE protocols, pooled if a group has < 10 sessions):

    fixed        1629 ms for everyone: 1/(0.52 Hct + 0.38) s at Hct 0.45 (Lu 2004), the
                 hematocrit the fits already assume.
    roimedian    the session's median AIF-voxel T1, applied to every AIF voxel.
    shrink-phys  x pulled toward the group median with weight tau^2 / Var(x), tau = 0.04
                 (true between-subject blood-T1 spread of about 4% from hematocrit).
    shrink-data  as above, weight = Cov(visit 1, visit 2) / Var(x) over the group's same-protocol
                 pairs, leaving the session's own subject out.
    outlier      x clamped to the group median +/- 1.5 robust SD (1.4826 MAD): about 13% of
                 sessions; at 2.5 SD only 6 of 262 would move.
    sexhct       Hct 0.45 (M) or 0.40 (F), its Lu blood T1, and that hematocrit in the plasma
                 conversion; unknown sex gets 0.45.
    subjmean     the geometric mean of the subject's same-protocol pair (both visits get it);
                 sessions outside a pair keep their own value. A diagnostic, not a method.
    ampnorm      (scale) aif_scale = group median tail level / session tail level, using
                 Stage B's `cp_tail_mean_mM` (needs fits from a version that records it).

Plan: project-management/projects/soft-test-retest/soft_test_retest.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

Key = Tuple[str, str]
TAU_PHYS = 0.04
OUTLIER_SD = 1.5
MIN_GROUP = 10
HCT_DEFAULT, HCT_FEMALE = 0.45, 0.40


def lu_blood_t1_ms(hct: float) -> float:
    """Blood T1 at 3 T from hematocrit, 1/T1 = 0.52 Hct + 0.38 (s^-1), Lu et al. 2004."""
    return 1000.0 / (0.52 * hct + 0.38)


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_stage(fits: Path, stage: str) -> Dict[Key, dict]:
    out: Dict[Key, dict] = {}
    for f in sorted(fits.glob("sub-*/ses-*/dce_pipeline_run.json")):
        record = json.loads(f.read_text(encoding="utf-8")).get("stages", {}).get(stage, {})
        if record.get("status") == "ok":
            out[(f.parent.parent.name, f.parent.name)] = record
    return out


def groups_for(keys: List[Key], session_table: Path) -> Dict[Key, str]:
    protocol = {(r["subject"], r["session"]): r["protocol"] for r in read_tsv(session_table)}
    group = {k: protocol.get(k, "unknown") for k in keys}
    sizes: Dict[str, int] = {}
    for g in group.values():
        sizes[g] = sizes.get(g, 0) + 1
    return {k: (g if sizes[g] >= MIN_GROUP else "pooled") for k, g in group.items()}


def same_protocol_pairs(pairs: Path) -> List[Tuple[str, Key, Key]]:
    return [(p["subject"], (p["subject"], p["session_a"]), (p["subject"], p["session_b"]))
            for p in read_tsv(pairs) if p["pair_class"] == "same_protocol"]


def build_tables(args: argparse.Namespace) -> None:
    stage_a = read_stage(args.fits, "A")
    x = {k: math.log(float(r["blood_t1_median_ms"])) for k, r in stage_a.items()
         if r.get("blood_t1_median_ms") and r.get("blood_t1_source") == "aif_t1_map"}
    keys = sorted(x)
    group = groups_for(keys, args.session_table)
    pairs = [p for p in same_protocol_pairs(args.pairs) if p[1] in x and p[2] in x]
    sex = {r["participant_id"]: r.get("sex", "") for r in read_tsv(args.participants)}

    methods: Dict[str, dict] = {}
    centre: Dict[str, float] = {}
    for g in sorted(set(group.values())):
        xs = np.array([x[k] for k in keys if group[k] == g])
        med = float(np.median(xs))
        mad_sd = 1.4826 * float(np.median(np.abs(xs - med)))
        var = float(np.var(xs, ddof=1))
        gp = [p for p in pairs if group[p[1]] == g]
        w_loso: Dict[str, float] = {}
        for subject in {p[0] for p in gp}:
            rest = [p for p in gp if p[0] != subject]
            if not rest:
                continue
            a = np.array([x[p[1]] - med for p in rest]); b = np.array([x[p[2]] - med for p in rest])
            pooled = np.concatenate([a, b])
            w_loso[subject] = float(np.clip(np.mean(a * b) / np.mean(pooled ** 2), 0.0, 1.0))
        a = np.array([x[p[1]] - med for p in gp]); b = np.array([x[p[2]] - med for p in gp])
        w_all = float(np.clip(np.mean(a * b) / np.mean(np.concatenate([a, b]) ** 2), 0.0, 1.0)) if gp else 0.0
        centre[g] = med
        methods[g] = dict(
            n_sessions=int(xs.size), n_pairs=len(gp), median_ms=math.exp(med), robust_sd_log=mad_sd,
            var_log=var, w_phys=float(min(1.0, TAU_PHYS ** 2 / var)), w_data_all=w_all,
            w_data_loso_range=[min(w_loso.values()), max(w_loso.values())] if w_loso else None,
            clamp_ms=[math.exp(med - OUTLIER_SD * mad_sd), math.exp(med + OUTLIER_SD * mad_sd)],
        )
        methods[g]["_w_loso"] = w_loso

    pair_of = {}
    for subject, ka, kb in pairs:
        pair_of[ka] = pair_of[kb] = (ka, kb)

    tables: Dict[str, Dict[str, dict]] = {name: {} for name in (
        "fixed", "roimedian", "shrink-phys", "shrink-data", "outlier", "sexhct", "subjmean")}
    rows = []
    for k in keys:
        g, m = group[k], methods[group[k]]
        d = x[k] - centre[g]
        w_data = m["_w_loso"].get(k[0], m["w_data_all"])
        s = sex.get(k[0], "")
        hct = HCT_FEMALE if s == "F" else HCT_DEFAULT
        values = {
            "fixed": lu_blood_t1_ms(HCT_DEFAULT),
            "roimedian": math.exp(x[k]),
            "shrink-phys": math.exp(centre[g] + m["w_phys"] * d),
            "shrink-data": math.exp(centre[g] + w_data * d),
            "outlier": math.exp(centre[g] + float(np.clip(d, -OUTLIER_SD * m["robust_sd_log"], OUTLIER_SD * m["robust_sd_log"]))),
            "sexhct": lu_blood_t1_ms(hct),
            "subjmean": math.exp(0.5 * (x[pair_of[k][0]] + x[pair_of[k][1]])) if k in pair_of else math.exp(x[k]),
        }
        name = f"{k[0]}/{k[1]}"
        for arm, value in values.items():
            tables[arm][name] = {"blood_t1_ms": round(value, 3)}
        tables["sexhct"][name]["hematocrit"] = hct
        rows.append({"subject": k[0], "session": k[1], "group": g, "sex": s, "measured_ms": round(math.exp(x[k]), 3),
                     **{arm: round(v, 3) for arm, v in values.items()}, "shrink_data_w": round(w_data, 4)})

    args.out.mkdir(parents=True, exist_ok=True)
    for arm, table in tables.items():
        (args.out / f"overrides_{arm}.json").write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    with open(args.out / "blood_t1_values.tsv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    for m in methods.values():
        m.pop("_w_loso")
    (args.out / "blood_t1_methods.json").write_text(json.dumps(
        {"fits": str(args.fits), "tau_phys": TAU_PHYS, "outlier_sd": OUTLIER_SD, "groups": methods}, indent=2) + "\n")
    print(json.dumps(methods, indent=1))
    print(f"{len(keys)} sessions -> {args.out}")


def build_scale(args: argparse.Namespace) -> None:
    stage_b = read_stage(args.fits, "B")
    tail = {k: float(r["cp_tail_mean_mM"]) for k, r in stage_b.items() if r.get("cp_tail_mean_mM") is not None}
    if not tail:
        raise SystemExit(f"no cp_tail_mean_mM in {args.fits}: those fits predate the tail record")
    bad = sorted(k for k, v in tail.items() if not v > 0)
    if bad:
        raise SystemExit(f"non-positive tail level in {len(bad)} sessions, e.g. {bad[0]}")
    keys = sorted(tail)
    group = groups_for(keys, args.session_table)
    target = {g: float(np.median([tail[k] for k in keys if group[k] == g])) for g in set(group.values())}
    table = {f"{k[0]}/{k[1]}": {"aif_scale": round(target[group[k]] / tail[k], 6)} for k in keys}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overrides_ampnorm.json").write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    scales = np.array([v["aif_scale"] for v in table.values()])
    summary = {"fits": str(args.fits), "target_tail_mM": target,
               "scale_percentiles_5_50_95": np.percentile(scales, [5, 50, 95]).round(3).tolist()}
    (args.out / "ampnorm_methods.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tables", help="blood-T1 override tables for arms 1-6")
    t.add_argument("--fits", type=Path, required=True)
    t.add_argument("--session-table", type=Path, required=True)
    t.add_argument("--pairs", type=Path, required=True)
    t.add_argument("--participants", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("scale", help="AIF amplitude-normalisation table (arm 7)")
    s.add_argument("--fits", type=Path, required=True)
    s.add_argument("--session-table", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (build_tables if args.command == "tables" else build_scale)(args)


if __name__ == "__main__":
    main()
