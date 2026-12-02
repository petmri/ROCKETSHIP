"""Soft (longitudinal) test-retest: repeatability from routine repeat scans months apart.

The same-day test-retest study (testretest_study.py) has two scans minutes apart, so their
difference is measurement error. Routine repeat scans (USC-PPG: about a year apart, sometimes
at another site) also differ by real change. This module is the study around that:

- a session table (one row per session: subject, session, days since the subject's first
  session, site, protocol, covariates such as age) and pre-registered pairing rules that turn
  it into one pair per subject and pair class (same protocol; different site)
- the ROI medians of every arm (a pipeline or AIF variant fitted to the same scans), collected
  with testretest_study.collect_arm
- per arm: wSD, centred wSD (mean change removed), mean change per year, ICC(2,1) and the
  first session's correlation with age, with subject-bootstrap intervals
- per arm against the reference arm: wSD^2 difference (the shared real change cancels),
  centred wSD ratio, ICC difference, and the change in the age correlation
- a development / held-out split of subjects: arms are tuned on development; held_out is
  refused until the pre-registration is complete and signed off

Statistics: repeatability.py. Plan: project-management/projects/soft-test-retest/.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import repeatability as rp
import testretest_study as ts

SESSION_COLUMNS = ("subject", "session", "days", "site", "protocol", "age", "relaxivity")
PAIR_COLUMNS = (
    "subject", "pair_class", "session_a", "session_b", "years", "site_a", "site_b",
    "protocol_a", "protocol_b", "relaxivity_a", "relaxivity_b", "age_a", "split",
)
GROUP_KEYS = ("pair_class", "arm", "model", "region", "parameter")
MODES = ("synthetic", "development", "held_out", "pooled")
PAIR_CLASSES = ("same_protocol", "cross_site")
REQUIRED_DECISIONS = (
    "reference_arm", "primary_endpoint.model", "primary_endpoint.region",
    "primary_endpoint.parameter", "primary_endpoint.pair_class",
    "regional_value.ktrans_floor", "regional_value.report_kept_fraction_below", "icc",
    "pairing.min_years", "pairing.max_years", "pairing.allow_relaxivity_change",
    "pairing.allow_cross_site_protocol_change",
    "better_arm.icc_diff_margin", "better_arm.rho_age_diff_margin",
    "exclusions.max_displacement_mm", "exclusions.min_aif_fit_r2_adj",
    "exclusions.min_qof_reliable_fraction", "split.development_fraction", "split.seed",
    "confidence", "signed_off.by", "signed_off.date",
)
ICC_KINDS = {"pooled": "ICC_diff", "protocol_centred": "ICC_protocol_centred_diff"}
PLACEHOLDERS = {
    "pairing.min_years": 0.25, "pairing.max_years": 3.0, "pairing.allow_relaxivity_change": False,
    "pairing.allow_cross_site_protocol_change": True, "icc": "pooled",
    "confidence": 0.95, "split.development_fraction": 0.5, "split.seed": 20261130,
}


# --------------------------------------------------------------------------- session lists


def read_session_list(spec: str) -> List[Tuple[str, str]]:
    """Sessions from ``file.txt`` (lines ``sub-X/ses-Y``, ``#`` comments) or ``file.json:list``.

    The JSON form reads ``lists.<list>.cases`` from a case-list file such as AutoAIF's
    ``case_lists.json``. Returns (subject, session) tuples in file order.
    """
    path_text, _, name = spec.partition(".json:")
    if name:
        data = json.loads(Path(path_text + ".json").read_text(encoding="utf-8"))
        items = data["lists"][name]["cases"]
    else:
        items = [
            line.split("#", 1)[0].strip()
            for line in Path(spec).read_text(encoding="utf-8").splitlines()
        ]
    out: List[Tuple[str, str]] = []
    for item in items:
        if not item:
            continue
        subject, _, session = item.strip("/").partition("/")
        if not (subject.startswith("sub-") and session.startswith("ses-")):
            raise ValueError(f"not a sub-*/ses-* entry: {item!r}")
        out.append((subject, session))
    return out


# --------------------------------------------------------------------------- pre-registration


def missing_decisions(prereg: Mapping[str, Any]) -> List[str]:
    return [key for key in REQUIRED_DECISIONS if ts._lookup(prereg, key) is None]


def decision(prereg: Mapping[str, Any], key: str, mode: str, used: List[str]) -> Any:
    """A pre-registered value; in development/synthetic mode a named placeholder if undecided."""
    value = ts._lookup(prereg, key)
    if value is not None:
        return value
    if mode == "held_out":
        raise ts.BlindingError(f"pre-registration entry {key} is undecided")
    if key in PLACEHOLDERS:
        used.append(f"{key} = {PLACEHOLDERS[key]}")
        return PLACEHOLDERS[key]
    return None


def require_held_out(prereg: Mapping[str, Any]) -> None:
    missing = missing_decisions(prereg)
    if missing:
        raise ts.BlindingError(
            "The held-out subjects stay unread until the pre-registration is complete and "
            "signed off. Still undecided: " + ", ".join(missing)
        )


# --------------------------------------------------------------------------- pairing


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def build_pairs(
    sessions: Sequence[Mapping[str, Any]],
    *,
    min_years: float,
    max_years: float,
    allow_relaxivity_change: bool,
    eligible: Optional[Iterable[Tuple[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """One pair per subject and pair class, from consecutive sessions. Returns (pairs, log).

    Sessions are ordered by ``days``. Consecutive sessions whose interval lies in
    [min_years, max_years] are candidates; with ``allow_relaxivity_change`` false a
    candidate whose two sessions used different relaxivities (a contrast-agent change) is
    rejected. Of the candidates:

    - same_protocol: the earliest whose two sessions share site and protocol
    - cross_site:    the earliest whose sites differ

    The rule looks only at acquisition metadata, never at an outcome. ``log`` lists every
    subject with two or more eligible sessions that got no pair in a class, with the reason.
    """
    keep = set(eligible) if eligible is not None else None
    by_subject: Dict[str, List[Mapping[str, Any]]] = {}
    for row in sessions:
        key = (str(row["subject"]), str(row["session"]))
        if keep is not None and key not in keep:
            continue
        if not math.isfinite(_num(row.get("days"))):
            continue
        by_subject.setdefault(key[0], []).append(row)

    pairs: List[Dict[str, Any]] = []
    log: List[Dict[str, Any]] = []
    for subject, rows in sorted(by_subject.items()):
        rows = sorted(rows, key=lambda r: _num(r["days"]))
        if len(rows) < 2:
            continue
        found: Dict[str, Dict[str, Any]] = {}
        reasons: Dict[str, List[str]] = {c: [] for c in PAIR_CLASSES}
        for first, second in zip(rows, rows[1:]):
            years = (_num(second["days"]) - _num(first["days"])) / 365.25
            same = first["site"] == second["site"] and first["protocol"] == second["protocol"]
            pair_class = "same_protocol" if same else ("cross_site" if first["site"] != second["site"] else None)
            if pair_class is None:
                reasons["same_protocol"].append(f"{first['session']}-{second['session']}: same site, protocol changed")
                continue
            if pair_class in found:
                continue
            problem = ""
            if not min_years <= years <= max_years:
                problem = f"interval {years:.2f} y outside [{min_years}, {max_years}]"
            elif not allow_relaxivity_change and str(first.get("relaxivity")) != str(second.get("relaxivity")):
                problem = "relaxivity changed (contrast agent)"
            if problem:
                reasons[pair_class].append(f"{first['session']}-{second['session']}: {problem}")
                continue
            found[pair_class] = {
                "subject": subject, "pair_class": pair_class,
                "session_a": first["session"], "session_b": second["session"], "years": round(years, 4),
                "site_a": first["site"], "site_b": second["site"],
                "protocol_a": first["protocol"], "protocol_b": second["protocol"],
                "relaxivity_a": first.get("relaxivity", ""), "relaxivity_b": second.get("relaxivity", ""),
                "age_a": first.get("age", ""),
            }
        pairs.extend(found[c] for c in PAIR_CLASSES if c in found)
        for pair_class in PAIR_CLASSES:
            if pair_class not in found and reasons[pair_class]:
                log.append({"subject": subject, "pair_class": pair_class, "reason": "; ".join(reasons[pair_class])})
    return pairs, log


def drop_protocol_changes(pairs: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Drop cross_site pairs whose protocol changed between sessions. Returns (kept, dropped).

    Applied when the analysis reads pairs, not when they are built, so the subject split
    made from the full pair table stays as it is.
    """
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for pair in pairs:
        changed = pair["pair_class"] == "cross_site" and str(pair["protocol_a"]) != str(pair["protocol_b"])
        (dropped if changed else kept).append(dict(pair))
    return kept, dropped


def low_kept_fraction(rows: Sequence[Mapping[str, Any]], below: float) -> List[Dict[str, Any]]:
    """Ktrans regions whose median uses fewer than ``below`` of the region's voxels (the floor rule)."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row["parameter"] != "Ktrans" or "n_used" not in row:
            continue
        n_voxels, n_used = _num(row["n_voxels"]), _num(row["n_used"])
        if n_voxels > 0 and math.isfinite(n_used) and n_used / n_voxels < below:
            out.append({k: row[k] for k in ("subject", "session", "pipeline", "model", "region")}
                       | {"n_voxels": int(n_voxels), "n_used": int(n_used), "kept_fraction": n_used / n_voxels})
    return out


# --------------------------------------------------------------------------- outliers and harmonisation

DISPLAY_SCALE = {"Ktrans": 1e3, "vp": 1e2}  # Ktrans in 1e-3 /min and vp in % (the units the lab reports)


def remove_outliers(
    rows: Sequence[Mapping[str, Any]], z_threshold: float = 3.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Drop session values more than ``z_threshold`` SD from the mean of their group.

    A group is one arm, model, region and parameter over every session in ``rows``; the rule
    is the lab's (in-house_toolbox pipeline_paper_utils.remove_outliers: |z| >= 3 removed,
    two-sided, sample SD). A dropped value removes that session's pair for that measure in
    that arm only; contrasts then use the pairs both arms still have. Returns (kept, log).
    """
    groups: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["pipeline"]), str(row["model"]), str(row["region"]), str(row["parameter"])), []).append(row)
    kept: List[Dict[str, Any]] = []
    log: List[Dict[str, Any]] = []
    for group, members in groups.items():
        values = np.array([_num(r["value"]) for r in members])
        finite = values[np.isfinite(values)]
        mean = float(finite.mean()) if finite.size else math.nan
        sd = float(finite.std(ddof=1)) if finite.size > 1 else math.nan
        for row, value in zip(members, values):
            z = (value - mean) / sd if sd and math.isfinite(sd) and sd > 0 else 0.0
            if math.isfinite(value) and abs(z) >= z_threshold:
                log.append({"subject": row["subject"], "session": row["session"], "pipeline": group[0],
                            "model": group[1], "region": group[2], "parameter": group[3],
                            "value": value, "z": z, "mean": mean, "sd": sd})
            else:
                kept.append(dict(row))
    return kept, log


def combat_harmonise(
    rows: Sequence[Mapping[str, Any]],
    sessions: Mapping[Tuple[str, str], Mapping[str, Any]],
    *,
    batch: str = "site",
    log_shift: float = 0.1,
    min_batch_sessions: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Remove scanner/site effects with neuroCombat, the way the lab's pipeline paper does.

    in-house_toolbox pipeline_paper_analysis.harmonize_data: values are log-transformed with a
    shift of 0.1 (in display units: Ktrans 1e-3 /min, vp %), harmonised with neuroCombat
    (parametric empirical Bayes; batch = ``batch`` column of ``sessions``; age continuous and
    sex categorical kept as biological covariates), then transformed back. One neuroCombat fit
    per arm, model and parameter, with the regions as features, over every session that has
    all of them. Each fit adjusts both the location and the scale of each batch.

    Sessions are left out (and logged) when a feature is missing, age, sex or batch is
    missing, or their batch has fewer than ``min_batch_sessions`` sessions: a batch of one
    subject cannot be told apart from that subject. Returns (rows, dropped log, batch
    estimates).
    """
    try:
        import pandas as pd
        from neuroCombat import neuroCombat
    except ImportError as error:  # optional: only this analysis needs them
        raise SystemExit("ComBat harmonisation needs neuroCombat and pandas (pip install neuroCombat pandas)") from error

    groups: Dict[Tuple[str, str, str], Dict[Tuple[str, str], Dict[str, Mapping[str, Any]]]] = {}
    for row in rows:
        key = (str(row["pipeline"]), str(row["model"]), str(row["parameter"]))
        groups.setdefault(key, {}).setdefault((str(row["subject"]), str(row["session"])), {})[str(row["region"])] = row
    out: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    estimates: List[Dict[str, Any]] = []
    for (arm, model, parameter), by_session in sorted(groups.items()):
        regions = sorted({region for regs in by_session.values() for region in regs})
        scale = DISPLAY_SCALE.get(parameter, 1.0)

        def reason(key: Tuple[str, str], regs: Mapping[str, Any]) -> str:
            meta = sessions.get(key, {})
            if set(regs) != set(regions) or not all(math.isfinite(_num(regs[r]["value"])) for r in regions):
                return "a region value is missing"
            if not math.isfinite(_num(meta.get("age"))) or str(meta.get("sex", "")) in ("", "n/a", "nan"):
                return "age or sex missing"
            if not meta.get(batch):
                return f"{batch} missing"
            if any(_num(regs[r]["value"]) * scale + log_shift <= 0 for r in regions):
                return "value below -shift (log undefined)"
            return ""

        usable = {k: regs for k, regs in by_session.items() if not reason(k, regs)}
        counts: Dict[str, int] = {}
        for key in usable:
            counts[str(sessions[key][batch])] = counts.get(str(sessions[key][batch]), 0) + 1
        small = {b for b, n in counts.items() if n < min_batch_sessions}
        for key, regs in by_session.items():
            why = reason(key, regs) or (f"{batch} {sessions[key][batch]} has under {min_batch_sessions} sessions"
                                        if str(sessions[key][batch]) in small else "")
            if why:
                dropped += [{"subject": key[0], "session": key[1], "pipeline": arm, "model": model,
                             "parameter": parameter, "reason": why}]
        keys = sorted(k for k in usable if str(sessions[k][batch]) not in small)
        if len({str(sessions[k][batch]) for k in keys}) < 2:
            out += [dict(usable[k][r]) for k in keys for r in regions]
            continue
        data = np.array([[math.log(_num(usable[k][r]["value"]) * scale + log_shift) for k in keys] for r in regions])
        covars = pd.DataFrame({
            "batch": [str(sessions[k][batch]) for k in keys],
            "age": [_num(sessions[k]["age"]) for k in keys],
            "sex": [str(sessions[k]["sex"]) for k in keys],
        })
        with contextlib.redirect_stdout(io.StringIO()):  # neuroCombat prints progress
            fit = neuroCombat(dat=data, covars=covars, batch_col="batch", categorical_cols=["sex"],
                              continuous_cols=["age"], eb=True, parametric=True)
        harmonised = (np.exp(np.asarray(fit["data"])) - log_shift) / scale
        for j, k in enumerate(keys):
            for i, r in enumerate(regions):
                out.append({**usable[k][r], "value": float(harmonised[i, j]), "value_raw": usable[k][r]["value"]})
        batches = list(fit["estimates"]["batches"])
        for b_index, name in enumerate(batches):
            for i, r in enumerate(regions):
                estimates.append({"pipeline": arm, "model": model, "parameter": parameter, "region": r, "batch": name,
                                  "n_sessions": counts[str(name)],
                                  "gamma_star": float(np.asarray(fit["estimates"]["gamma.star"])[b_index, i]),
                                  "delta_star": float(np.asarray(fit["estimates"]["delta.star"])[b_index, i])})
    return out, dropped, estimates


def session_covariates(
    session_table: Sequence[Mapping[str, Any]], participants: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Per session: site, protocol and age from the session table, sex from participants.tsv."""
    sex = {str(r["participant_id"]): str(r.get("sex", "")) for r in participants}
    return {(str(r["subject"]), str(r["session"])): {
        "site": r.get("site", ""), "protocol": r.get("protocol", ""), "age": _num(r.get("age")),
        "sex": sex.get(str(r["subject"]), ""),
    } for r in session_table}


def assign_split(pairs: List[Dict[str, Any]], development_fraction: float, seed: int) -> None:
    """Set each pair's 'split' by subject, stratified by the first session's protocol."""
    stratum_of: Dict[str, str] = {}
    for pair in sorted(pairs, key=lambda p: (p["subject"], p["pair_class"] != "same_protocol")):
        stratum_of.setdefault(str(pair["subject"]), str(pair["protocol_a"]))
    by_stratum: Dict[str, List[str]] = {}
    for subject, stratum in stratum_of.items():
        by_stratum.setdefault(stratum, []).append(subject)
    assignment = rp.stratified_split(by_stratum, development_fraction, seed)
    for pair in pairs:
        pair["split"] = assignment[str(pair["subject"])]


# --------------------------------------------------------------------------- analysis


def _values_by_session(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, ...], Dict[Tuple[str, str], float]]:
    out: Dict[Tuple[str, ...], Dict[Tuple[str, str], float]] = {}
    for row in rows:
        group = (str(row["pipeline"]), str(row["model"]), str(row["region"]), str(row["parameter"]))
        key = (str(row["subject"]), str(row["session"]))
        target = out.setdefault(group, {})
        if key in target:
            raise ValueError(f"duplicate row for {key} in {group}")
        target[key] = float(row["value"])
    return out


MIN_STRATUM_PAIRS = 5
DOMINANT_PAIR_SHARE = 0.5


def bootstrap_strata(pairs: Sequence[Mapping[str, Any]], min_size: int = MIN_STRATUM_PAIRS) -> List[str]:
    """Bootstrap stratum per pair: the first session's protocol, with small strata pooled.

    A stratum of one pair is drawn in every resample, so whatever that pair does is never
    resampled and the interval comes out too narrow. Strata with fewer than ``min_size``
    pairs are pooled into "pooled"; if the pool is still too small it joins the largest
    stratum.
    """
    labels = [str(p["protocol_a"]) for p in pairs]
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    small = {label for label, n in counts.items() if n < min_size}
    if not small:
        return labels
    pooled_size = sum(counts[label] for label in small)
    large = {label: n for label, n in counts.items() if label not in small}
    target = "pooled" if pooled_size >= min_size or not large else max(sorted(large), key=large.get)
    return [target if label in small else label for label in labels]


def max_pair_share(a: np.ndarray, b: np.ndarray) -> float:
    """Largest single pair's share of the summed squared centred differences (1/n is even)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    sq = (d - d.mean()) ** 2
    total = float(sq.sum())
    return float(sq.max() / total) if total > 0 else float("nan")


def protocol_levels(protocols: Sequence[str], min_size: int = MIN_STRATUM_PAIRS) -> List[str]:
    """Protocol per session, with protocols seen in fewer than ``min_size`` sessions pooled."""
    counts: Dict[str, int] = {}
    for label in protocols:
        counts[label] = counts.get(label, 0) + 1
    return [label if counts[label] >= min_size else "pooled" for label in protocols]


def icc_protocol_centred(a: np.ndarray, b: np.ndarray, levels_a: np.ndarray, levels_b: np.ndarray) -> float:
    """ICC(2,1) after removing each protocol's mean from the sessions acquired with it.

    Protocols differ in level (vendor, field strength), so a pooled ICC counts that offset as
    between-subject spread. Centring each session on its own protocol's mean (over both
    sessions of every pair) leaves only within-protocol differences between subjects.
    Levels are numeric codes so the bootstrap can resample them with the values.
    """
    a, b = np.asarray(a, float).copy(), np.asarray(b, float).copy()
    la, lb = np.asarray(levels_a), np.asarray(levels_b)
    for level in np.unique(np.concatenate([la, lb])):
        centre = np.concatenate([a[la == level], b[lb == level]]).mean()
        a[la == level] -= centre
        b[lb == level] -= centre
    return rp.icc_2_1(a, b)


def _protocol_codes(pairs: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Numeric protocol level of each pair's first and second session (rare protocols pooled)."""
    levels = protocol_levels([str(p["protocol_a"]) for p in pairs] + [str(p["protocol_b"]) for p in pairs])
    codes = {label: float(i) for i, label in enumerate(sorted(set(levels)))}
    return (np.array([codes[x] for x in levels[:len(pairs)]]), np.array([codes[x] for x in levels[len(pairs):]]))


def icc_protocol_centred_difference(new_a, new_b, ref_a, ref_b, level_a, level_b) -> float:
    return icc_protocol_centred(new_a, new_b, level_a, level_b) - icc_protocol_centred(ref_a, ref_b, level_a, level_b)


def _ci(statistic: Callable[..., float], arrays: Sequence[np.ndarray], strata: Sequence[str], confidence: float, n_boot: int, seed: int):
    return rp.bootstrap_ci(statistic, *arrays, n_boot=n_boot, confidence=confidence, seed=seed, strata=strata)


def analyse(
    roi_rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    *,
    reference_arm: str,
    confidence: float,
    n_boot: int = 2000,
    seed: int = 0,
    primary_endpoint: Optional[Mapping[str, Any]] = None,
    icc: str = "pooled",
    better_arm: Optional[Mapping[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Metrics per (pair_class, arm, model, region, parameter) and contrasts with the reference arm.

    ``roi_rows`` use testretest_study's table, with the arm in the 'pipeline' column. Only
    pairs present in ``pairs`` are used, so the caller decides the split. Contrasts are made
    on the subjects every compared arm has, so arms are always compared on the same scans.

    ``icc`` names the ICC the flattening guard uses ("pooled" or "protocol_centred"). With
    ``better_arm`` margins ({"icc_diff_margin", "rho_age_diff_margin"}), each contrast gets a
    verdict: "better" when the wSD^2-difference interval lies below 0 and the lower limits of
    that ICC difference and of rho_age_diff are not below minus their margins.
    """
    if icc not in ICC_KINDS:
        raise ValueError(f"icc must be one of {sorted(ICC_KINDS)}")
    values = _values_by_session(roi_rows)
    by_class: Dict[str, List[Mapping[str, Any]]] = {}
    for pair in pairs:
        by_class.setdefault(str(pair["pair_class"]), []).append(pair)

    metrics: List[Dict[str, Any]] = []
    by_protocol: List[Dict[str, Any]] = []
    contrasts: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    primary = {k: (primary_endpoint or {}).get(k) for k in ("model", "region", "parameter", "pair_class")}

    def arrays_for(group: Tuple[str, ...], members: Sequence[Mapping[str, Any]]):
        table = values.get(group, {})
        kept = [p for p in members
                if math.isfinite(table.get((p["subject"], p["session_a"]), math.nan))
                and math.isfinite(table.get((p["subject"], p["session_b"]), math.nan))]
        a = np.array([table[(p["subject"], p["session_a"])] for p in kept])
        b = np.array([table[(p["subject"], p["session_b"])] for p in kept])
        return kept, a, b

    for pair_class, members in sorted(by_class.items()):
        for group in sorted(values):
            arm, model, region, parameter = group
            labels = {"pair_class": pair_class, "arm": arm, "model": model, "region": region, "parameter": parameter}
            kept, a, b = arrays_for(group, members)
            dropped += [{**labels, "subject": p["subject"], "reason": "value missing or not finite"}
                        for p in members if p not in kept]
            if len(kept) < 3:
                dropped.append({**labels, "subject": "*", "reason": f"only {len(kept)} complete pair(s)"})
                continue
            years = np.array([float(p["years"]) for p in kept])
            ages = np.array([_num(p.get("age_a")) for p in kept])
            strata = bootstrap_strata(kept)
            row: Dict[str, Any] = {**labels, **rp.paired_metrics(a, b)}
            row["wSD_centered"] = rp.within_subject_sd_centered(a, b)
            row["max_pair_share"] = max_pair_share(a, b)
            row["mean_change_per_year"] = rp.mean_change(a, b, years)
            row["median_years"] = float(np.median(years))
            row["rho_age"] = rp.spearman_rho(a, ages) if np.isfinite(ages).all() else float("nan")
            for name, statistic in (("wSD_centered", rp.within_subject_sd_centered), ("ICC_2_1", rp.icc_2_1)):
                low, high = _ci(statistic, (a, b), strata, confidence, n_boot, seed)
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = low, high
            level_a, level_b = _protocol_codes(kept)
            row["ICC_protocol_centred"] = icc_protocol_centred(a, b, level_a, level_b)
            row["ICC_protocol_centred_ci_low"], row["ICC_protocol_centred_ci_high"] = _ci(
                icc_protocol_centred, (a, b, level_a, level_b), strata, confidence, n_boot, seed)
            metrics.append(row)
            first = np.array([str(p["protocol_a"]) for p in kept])
            for protocol in sorted(set(first.tolist())):
                sel = first == protocol
                if sel.sum() < MIN_STRATUM_PAIRS:
                    continue
                low, high = _ci(rp.icc_2_1, (a[sel], b[sel]), None, confidence, n_boot, seed)
                by_protocol.append({
                    **labels, "protocol_a": protocol, "n": int(sel.sum()),
                    "mean": float(np.concatenate([a[sel], b[sel]]).mean()),
                    "wSD_centered": rp.within_subject_sd_centered(a[sel], b[sel]),
                    "ICC_2_1": rp.icc_2_1(a[sel], b[sel]), "ICC_2_1_ci_low": low, "ICC_2_1_ci_high": high,
                })
            pair_rows += [{**labels, "subject": p["subject"], "years": p["years"], "first": x, "second": y}
                          for p, x, y in zip(kept, a, b)]

        arms = sorted({g[0] for g in values})
        if reference_arm not in arms:
            continue
        for group in sorted(values):
            arm, model, region, parameter = group
            if arm == reference_arm:
                continue
            ref_group = (reference_arm, model, region, parameter)
            if ref_group not in values:
                continue
            kept_new, _, _ = arrays_for(group, members)
            kept_ref, _, _ = arrays_for(ref_group, members)
            common = [p for p in kept_new if p in kept_ref]
            if len(common) < 4:
                continue
            new_a = np.array([values[group][(p["subject"], p["session_a"])] for p in common])
            new_b = np.array([values[group][(p["subject"], p["session_b"])] for p in common])
            ref_a = np.array([values[ref_group][(p["subject"], p["session_a"])] for p in common])
            ref_b = np.array([values[ref_group][(p["subject"], p["session_b"])] for p in common])
            strata = bootstrap_strata(common)
            arrays = (new_a, new_b, ref_a, ref_b)
            labels = {"pair_class": pair_class, "arm": arm, "reference_arm": reference_arm,
                      "model": model, "region": region, "parameter": parameter}
            out: Dict[str, Any] = {**labels, "n": len(common), "confidence": confidence}
            for name, statistic in (
                ("wSD2_diff", rp.wsd_squared_difference),
                ("wSD_ratio_centered", rp.wsd_ratio_centered),
                ("ICC_diff", rp.icc_difference),
            ):
                out[name] = statistic(*arrays)
                out[f"{name}_ci_low"], out[f"{name}_ci_high"] = _ci(statistic, arrays, strata, confidence, n_boot, seed)
            levelled = (*arrays, *_protocol_codes(common))
            out["ICC_protocol_centred_diff"] = icc_protocol_centred_difference(*levelled)
            out["ICC_protocol_centred_diff_ci_low"], out["ICC_protocol_centred_diff_ci_high"] = _ci(
                icc_protocol_centred_difference, levelled, strata, confidence, n_boot, seed)
            ages = np.array([_num(p.get("age_a")) for p in common])
            if np.isfinite(ages).all():
                # first-session value against age; ages are resampled with the same subjects
                def rho_diff(na, nb, ra, rb, ag):  # noqa: ARG001 - second sessions unused
                    return rp.spearman_rho(na, ag) - rp.spearman_rho(ra, ag)
                out["rho_age_diff"] = rho_diff(*arrays, ages)
                out["rho_age_diff_ci_low"], out["rho_age_diff_ci_high"] = _ci(
                    rho_diff, (*arrays, ages), strata, confidence, n_boot, seed)
            out["primary"] = bool(primary) and all(
                v is not None and labels.get(k) == v for k, v in primary.items())
            out["icc_guard"] = icc
            if better_arm and all(better_arm.get(k) is not None for k in ("icc_diff_margin", "rho_age_diff_margin")):
                guard = ICC_KINDS[icc]
                checks = (
                    out["wSD2_diff_ci_high"] < 0,
                    out[f"{guard}_ci_low"] >= -float(better_arm["icc_diff_margin"]),
                    out.get("rho_age_diff_ci_low", -math.inf) >= -float(better_arm["rho_age_diff_margin"]),
                )
                out["verdict"] = "better" if all(checks) else "not shown better"
            contrasts.append(out)
    return {"metrics": metrics, "by_protocol": by_protocol, "contrasts": contrasts,
            "pairs": pair_rows, "dropped": dropped}


def _icc_pooled_regions(*arrays: np.ndarray) -> float:
    """ICC(2,1) with each region's pair as its own row: arrays are first_r1, second_r1, first_r2, ..."""
    firsts, seconds = arrays[0::2], arrays[1::2]
    return rp.icc_2_1(np.concatenate(firsts), np.concatenate(seconds))


def _icc_pooled_regions_centred(*arrays: np.ndarray) -> float:
    """As _icc_pooled_regions, after removing each region's mean (both sessions) from its rows."""
    centred = []
    for first, second in zip(arrays[0::2], arrays[1::2]):
        centre = np.concatenate([first, second]).mean()
        centred += [first - centre, second - centre]
    return _icc_pooled_regions(*centred)


def icc_breakdown(
    pair_rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    *,
    confidence: float,
    n_boot: int = 2000,
    seed: int = 0,
    min_pairs: int = MIN_STRATUM_PAIRS,
) -> List[Dict[str, Any]]:
    """ICC(2,1) per arm and parameter for GM, WM and both regions pooled, overall and by site.

    ``pair_rows`` are analyse()'s pair values (after any harmonisation and outlier removal).
    Site groups use same_protocol pairs, whose two sessions share a site; sites with fewer than
    ``min_pairs`` pairs are skipped. "GM+WM" adds both regions' pairs of a subject as separate
    rows of one ICC (subjects with both regions only); its bootstrap resamples subjects, so a
    subject's two rows stay together. Because the regions differ in level, the pooled ICC
    counts that difference as between-row spread; ``ICC_region_centred`` removes each region's
    mean first. Intervals: percentile bootstrap, stratified by first-session protocol overall.
    """
    meta = {(str(p["subject"]), str(p["pair_class"])): p for p in pairs}
    values: Dict[Tuple[str, str, str, str], Dict[str, Dict[str, Tuple[float, float]]]] = {}
    for row in pair_rows:
        key = (str(row["pair_class"]), str(row["arm"]), str(row["model"]), str(row["parameter"]))
        values.setdefault(key, {}).setdefault(str(row["region"]), {})[str(row["subject"])] = (
            float(row["first"]), float(row["second"]))
    out: List[Dict[str, Any]] = []
    for (pair_class, arm, model, parameter), by_region in sorted(values.items()):
        regions = sorted(by_region)
        subjects_all = sorted({s for r in regions for s in by_region[r]})
        sites: Dict[str, List[str]] = {"all": subjects_all}
        if pair_class == "same_protocol":
            for subject in subjects_all:
                sites.setdefault(str(meta[(subject, pair_class)]["site_a"]), []).append(subject)
        for site, members in sites.items():
            labels = {"pair_class": pair_class, "arm": arm, "model": model, "parameter": parameter, "site": site}
            for region_set in [[r] for r in regions] + ([regions] if len(regions) > 1 else []):
                kept = [s for s in members if all(s in by_region[r] for r in region_set)]
                if len(kept) < min_pairs:
                    continue
                arrays = []
                for r in region_set:
                    arrays += [np.array([by_region[r][s][0] for s in kept]), np.array([by_region[r][s][1] for s in kept])]
                strata = bootstrap_strata([meta[(s, pair_class)] for s in kept]) if site == "all" else None
                row: Dict[str, Any] = {**labels, "regions": "+".join(region_set), "n_pairs": len(kept),
                                       "n_points": len(kept) * len(region_set)}
                row["ICC"] = _icc_pooled_regions(*arrays)
                row["ICC_ci_low"], row["ICC_ci_high"] = _ci(_icc_pooled_regions, arrays, strata, confidence, n_boot, seed)
                if len(region_set) > 1:
                    row["ICC_region_centred"] = _icc_pooled_regions_centred(*arrays)
                    row["ICC_region_centred_ci_low"], row["ICC_region_centred_ci_high"] = _ci(
                        _icc_pooled_regions_centred, arrays, strata, confidence, n_boot, seed)
                out.append(row)
    return out


def synthetic_rows(
    pairs: Sequence[Mapping[str, Any]], noise_by_arm: Mapping[str, float], *,
    change_sd: float = 0.5, change_per_year: float = 0.2, between_sd: float = 2.0, seed: int = 0,
) -> List[Dict[str, Any]]:
    """ROI medians with known measurement noise per arm and real change shared by every arm."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for pair in pairs:
        truth = 10.0 + between_sd * rng.standard_normal()
        change = change_per_year * float(pair["years"]) + change_sd * rng.standard_normal()
        for arm, noise in noise_by_arm.items():
            for session, level in ((pair["session_a"], truth), (pair["session_b"], truth + change)):
                rows.append({
                    "subject": pair["subject"], "session": session, "cohort": "synthetic", "pipeline": arm,
                    "rater": "auto", "model": "patlak", "region": "WM", "parameter": "Ktrans",
                    "value": level + noise * rng.standard_normal(), "n_voxels": 1000, "n_finite": 1000,
                    "qof_reliable_fraction": 1.0,
                })
    return rows


# --------------------------------------------------------------------------- report

METRIC_COLUMNS = (
    *GROUP_KEYS, "n", "median_years", "mean", "wSD", "wSD_centered", "wSD_centered_ci_low",
    "wSD_centered_ci_high", "max_pair_share", "mean_change_per_year", "wCV_log", "ICC_2_1", "ICC_2_1_ci_low",
    "ICC_2_1_ci_high", "ICC_protocol_centred", "ICC_protocol_centred_ci_low", "ICC_protocol_centred_ci_high",
    "rho_age", "BA_bias", "BA_loa_low", "BA_loa_high", "BA_spread_vs_mean_p",
)
ICC_BREAKDOWN_COLUMNS = (
    "pair_class", "arm", "model", "parameter", "site", "regions", "n_pairs", "n_points",
    "ICC", "ICC_ci_low", "ICC_ci_high", "ICC_region_centred", "ICC_region_centred_ci_low", "ICC_region_centred_ci_high",
)
BY_PROTOCOL_COLUMNS = (
    *GROUP_KEYS, "protocol_a", "n", "mean", "wSD_centered", "ICC_2_1", "ICC_2_1_ci_low", "ICC_2_1_ci_high",
)
CONTRAST_COLUMNS = (
    "pair_class", "arm", "reference_arm", "model", "region", "parameter", "n",
    "wSD2_diff", "wSD2_diff_ci_low", "wSD2_diff_ci_high",
    "wSD_ratio_centered", "wSD_ratio_centered_ci_low", "wSD_ratio_centered_ci_high",
    "ICC_diff", "ICC_diff_ci_low", "ICC_diff_ci_high",
    "ICC_protocol_centred_diff", "ICC_protocol_centred_diff_ci_low", "ICC_protocol_centred_diff_ci_high",
    "rho_age_diff", "rho_age_diff_ci_low", "rho_age_diff_ci_high", "confidence", "primary", "icc_guard", "verdict",
)
BANNERS = {
    "synthetic": "SYNTHETIC DATA -- generated values with known noise per arm, not measurements.",
    "development": "DEVELOPMENT SUBJECTS ONLY -- for choosing and tuning arms. Not the reported result.",
    "held_out": "HELD-OUT SUBJECTS -- pre-registration complete and signed off.",
    "pooled": "EXPLORATORY -- development and held-out subjects pooled; rules set on the command line, not pre-registered.",
}


def write_report(
    out_dir: Path, results: Mapping[str, List[Dict[str, Any]]], *, mode: str,
    exclusions: Sequence[Mapping[str, Any]] = (), notes: Sequence[str] = (),
    low_kept: Sequence[Mapping[str, Any]] = (), low_kept_below: Optional[float] = None,
    extra_tables: Optional[Mapping[str, Tuple[Sequence[Mapping[str, Any]], Sequence[str]]]] = None,
    extra_sections: Sequence[str] = (),
) -> Path:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts.write_table(out_dir / "metrics.csv", results["metrics"], METRIC_COLUMNS)
    ts.write_table(out_dir / "by_protocol.csv", results.get("by_protocol", []), BY_PROTOCOL_COLUMNS)
    ts.write_table(out_dir / "contrasts.csv", results["contrasts"], CONTRAST_COLUMNS)
    ts.write_table(out_dir / "pairs.csv", results["pairs"], (*GROUP_KEYS, "subject", "years", "first", "second"))
    ts.write_table(out_dir / "dropped.csv", results["dropped"], (*GROUP_KEYS, "subject", "reason"))
    breakdown = results.get("icc_breakdown", [])
    ts.write_table(out_dir / "icc_breakdown.csv", breakdown, ICC_BREAKDOWN_COLUMNS)
    for name, (table_rows, columns) in (extra_tables or {}).items():
        ts.write_table(out_dir / name, table_rows, columns)
    ts.write_table(out_dir / "low_kept_fraction.csv", low_kept,
                   ("subject", "session", "pipeline", "model", "region", "n_voxels", "n_used", "kept_fraction"))
    ts.write_table(out_dir / "exclusions.csv", exclusions, ("subject", "session", "rater", "model", "region", "rule", "detail"))
    short_metrics = (*GROUP_KEYS, "n", "median_years", "wSD_centered", "wSD_centered_ci_low",
                     "wSD_centered_ci_high", "max_pair_share", "mean_change_per_year", "ICC_2_1",
                     "ICC_protocol_centred", "rho_age")
    short_contrasts = ("pair_class", "arm", "model", "region", "parameter", "n", "wSD2_diff",
                       "wSD2_diff_ci_low", "wSD2_diff_ci_high", "wSD_ratio_centered", "ICC_diff",
                       "ICC_protocol_centred_diff", "ICC_protocol_centred_diff_ci_low",
                       "ICC_protocol_centred_diff_ci_high", "rho_age_diff", "primary", "verdict")
    counts: Dict[Tuple[str, str], int] = {}
    for row in low_kept:
        key = (str(row["pipeline"]), str(row["region"]))
        counts[key] = counts.get(key, 0) + 1
    low_kept_text = ([
        f"## Regions summarised by few voxels ({len(low_kept)})", "",
        f"Ktrans medians over fewer than {low_kept_below:.0%} of the region's voxels (the rest at the "
        "Ktrans floor). Reported, not excluded; sessions in low_kept_fraction.csv.", "",
        ts._markdown_table([{"arm": a, "region": r, "sessions": n} for (a, r), n in sorted(counts.items())],
                           ("arm", "region", "sessions")),
    ] if low_kept_below is not None else [])
    dominated = [m for m in results["metrics"] if m.get("max_pair_share", 0) > DOMINANT_PAIR_SHARE]
    warnings = [
        f"{m['pair_class']} {m['arm']} {m['model']} {m['region']} {m['parameter']}: one pair holds "
        f"{m['max_pair_share']:.0%} of the squared within-subject differences."
        for m in dominated
    ]
    text = [
        "# Soft test-retest report", "", f"**{BANNERS[mode]}**", "",
        *[f"- {note}" for note in notes],
        f"- Bootstrap strata: first-session protocol; strata under {MIN_STRATUM_PAIRS} pairs are pooled.", "",
        *([f"## Dominated by one pair ({len(warnings)})", "",
           f"These results depend mostly on one pair (share > {DOMINANT_PAIR_SHARE:.0%}); check it before reading them.", "",
           *[f"- {w}" for w in warnings], ""] if warnings else []),
        *extra_sections,
        *low_kept_text,
        "## Arms against the reference", "",
        "wSD2_diff < 0: the arm adds less measurement variance than the reference (real change cancels).",
        "ICC_diff < 0 or rho_age_diff toward 0: the arm may be flattening real differences.", "",
        ts._markdown_table(results["contrasts"], short_contrasts),
        "## Repeatability by arm", "",
        "ICC_protocol_centred: ICC(2,1) after each session is centred on its protocol's mean, so a "
        "difference in level between protocols does not count as between-subject spread.", "",
        ts._markdown_table(results["metrics"], short_metrics),
        "## ICC by site and with GM and WM pooled (same_protocol)", "",
        "GM+WM: both regions' pairs as separate rows of one ICC; region-centred removes the GM-WM "
        "level difference. Full table, with intervals and cross_site: icc_breakdown.csv.", "",
        ts._markdown_table([r for r in breakdown if r["pair_class"] == "same_protocol"],
                           ("arm", "parameter", "site", "regions", "n_pairs", "ICC", "ICC_ci_low", "ICC_ci_high",
                            "ICC_region_centred")),
        "## Repeatability within each first-session protocol", "",
        f"Protocols with at least {MIN_STRATUM_PAIRS} pairs; unstratified bootstrap within the protocol.", "",
        ts._markdown_table(results.get("by_protocol", []),
                           (*GROUP_KEYS, "protocol_a", "n", "mean", "wSD_centered", "ICC_2_1",
                            "ICC_2_1_ci_low", "ICC_2_1_ci_high")),
        f"## Exclusions ({len(exclusions)})", "",
        ts._markdown_table(exclusions, ("subject", "session", "rule", "detail")),
        f"Pairs left out: {len(results['dropped'])} (dropped.csv). Full tables: metrics.csv, contrasts.csv.", "",
    ]
    path = out_dir / "report.md"
    path.write_text("\n".join(text), encoding="utf-8")
    return path


def read_tsv(path: Path) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t"))


def write_tsv(path: Path, rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
