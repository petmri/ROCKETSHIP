"""Soft (longitudinal) test-retest: pairing, split, analysis, arm derivation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "python"))

import run_softretest  # noqa: E402
import run_softretest_derive_arm as derive_arm  # noqa: E402
import softretest_study as ss  # noqa: E402
import testretest_study as ts  # noqa: E402

pytestmark = pytest.mark.unit


def session(subject, ses, days, site="A", protocol="P1", relaxivity=3.4, age=70):
    return {"subject": subject, "session": ses, "days": days, "site": site, "protocol": protocol,
            "relaxivity": relaxivity, "age": age}


RULE = {"min_years": 0.25, "max_years": 3.0, "allow_relaxivity_change": False}


# --------------------------------------------------------------------------- session lists


def test_read_session_list_text_and_case_list(tmp_path):
    text = tmp_path / "s.txt"
    text.write_text("# smoke\nsub-1/ses-01\n\nsub-2/ses-02  # second\n")
    assert ss.read_session_list(str(text)) == [("sub-1", "ses-01"), ("sub-2", "ses-02")]
    lists = tmp_path / "case_lists.json"
    lists.write_text(json.dumps({"lists": {"small": {"cases": ["sub-3/ses-01"]}}}))
    assert ss.read_session_list(f"{lists}:small") == [("sub-3", "ses-01")]
    bad = tmp_path / "bad.txt"
    bad.write_text("1/ses-01\n")
    with pytest.raises(ValueError):
        ss.read_session_list(str(bad))


# --------------------------------------------------------------------------- pairing


def test_pairs_take_the_earliest_consecutive_pair_per_class():
    rows = [
        session("sub-1", "ses-01", 0), session("sub-1", "ses-02", 370),
        session("sub-1", "ses-03", 740, site="B", protocol="P2"),
        session("sub-1", "ses-04", 1100, site="B", protocol="P2"),
    ]
    pairs, log = ss.build_pairs(rows, **RULE)
    got = {p["pair_class"]: (p["session_a"], p["session_b"]) for p in pairs}
    assert got == {"same_protocol": ("ses-01", "ses-02"), "cross_site": ("ses-02", "ses-03")}
    assert pairs[0]["years"] == pytest.approx(370 / 365.25, abs=1e-3)
    assert log == []


def test_pairs_order_by_days_not_session_label():
    rows = [session("sub-1", "ses-02", 400), session("sub-1", "ses-01", 0)]
    (pair,), _ = ss.build_pairs(rows, **RULE)
    assert (pair["session_a"], pair["session_b"]) == ("ses-01", "ses-02")


def test_pairs_reject_interval_and_agent_changes_and_log_why():
    rows = [
        session("sub-1", "ses-01", 0), session("sub-1", "ses-02", 30),            # 1 month: too short
        session("sub-2", "ses-01", 0), session("sub-2", "ses-02", 365, relaxivity=5.7),  # agent changed
        session("sub-3", "ses-01", 0), session("sub-3", "ses-02", 365, protocol="P2"),   # same site, new protocol
    ]
    pairs, log = ss.build_pairs(rows, **RULE)
    assert pairs == []
    reasons = {(r["subject"], r["pair_class"]): r["reason"] for r in log}
    assert "outside" in reasons[("sub-1", "same_protocol")]
    assert "relaxivity" in reasons[("sub-2", "same_protocol")]
    assert "protocol changed" in reasons[("sub-3", "same_protocol")]
    allowed, _ = ss.build_pairs(rows[2:4], min_years=0.25, max_years=3.0, allow_relaxivity_change=True)
    assert len(allowed) == 1


def test_pairs_respect_the_eligible_sessions():
    rows = [session("sub-1", "ses-01", 0), session("sub-1", "ses-02", 365), session("sub-1", "ses-03", 730)]
    (pair,), _ = ss.build_pairs(rows, eligible=[("sub-1", "ses-02"), ("sub-1", "ses-03")], **RULE)
    assert (pair["session_a"], pair["session_b"]) == ("ses-02", "ses-03")


def test_split_is_by_subject_reproducible_and_stratified():
    rows = []
    for i in range(40):
        protocol = "P1" if i < 20 else "P2"
        rows += [session(f"sub-{i:02d}", "ses-01", 0, protocol=protocol),
                 session(f"sub-{i:02d}", "ses-02", 365, protocol=protocol),
                 session(f"sub-{i:02d}", "ses-03", 730, site="B", protocol="P3")]
    pairs, _ = ss.build_pairs(rows, **RULE)
    ss.assign_split(pairs, 0.5, seed=3)
    by_subject = {}
    for p in pairs:
        by_subject.setdefault(p["subject"], set()).add(p["split"])
    assert all(len(s) == 1 for s in by_subject.values())  # both classes of a subject on one side
    first = {p["subject"]: p["split"] for p in pairs}
    p1 = [first[f"sub-{i:02d}"] for i in range(20)]
    assert p1.count("development") == 10
    again, _ = ss.build_pairs(rows, **RULE)
    ss.assign_split(again, 0.5, seed=3)
    assert [p["split"] for p in again] == [p["split"] for p in pairs]


# --------------------------------------------------------------------------- analysis


def synthetic_pairs(n=200):
    rows = []
    for i in range(n):
        protocol = "P1" if i % 2 else "P2"
        rows += [session(f"sub-{i:03d}", "ses-01", 0, protocol=protocol, age=50 + i % 40),
                 session(f"sub-{i:03d}", "ses-02", 400, protocol=protocol, age=51 + i % 40)]
    pairs, _ = ss.build_pairs(rows, **RULE)
    ss.assign_split(pairs, 0.5, 1)
    return pairs


def test_analyse_recovers_the_wsd_squared_difference():
    pairs = synthetic_pairs(400)
    rows = ss.synthetic_rows(pairs, {"ref": 0.6, "new": 0.3}, change_sd=0.8, seed=3)
    results = ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=300)
    (contrast,) = results["contrasts"]
    assert contrast["arm"] == "new" and contrast["n"] == 400
    truth = 0.3**2 - 0.6**2  # the shared change (SD 0.8) cancels
    assert contrast["wSD2_diff_ci_low"] <= truth <= contrast["wSD2_diff_ci_high"] < 0
    assert contrast["wSD2_diff"] == pytest.approx(truth, abs=0.1)
    metrics = {m["arm"]: m for m in results["metrics"]}
    # centred wSD includes the shared real change: sqrt(noise^2 + change_sd^2 / 2)
    assert metrics["ref"]["wSD_centered"] == pytest.approx(np.sqrt(0.6**2 + 0.8**2 / 2), rel=0.1)
    assert metrics["ref"]["median_years"] == pytest.approx(400 / 365.25, abs=1e-3)


def test_analyse_compares_arms_only_on_shared_subjects():
    pairs = synthetic_pairs(40)
    rows = ss.synthetic_rows(pairs, {"ref": 0.5, "new": 0.5}, seed=6)
    missing = pairs[0]
    rows = [r for r in rows if not (r["pipeline"] == "new" and r["subject"] == missing["subject"])]
    results = ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=100)
    (contrast,) = results["contrasts"]
    assert contrast["n"] == 39
    assert any(d["subject"] == missing["subject"] and d["arm"] == "new" for d in results["dropped"])


def test_protocol_offset_inflates_pooled_icc_but_not_the_centred_or_per_protocol_icc():
    pairs = synthetic_pairs(200)
    rng = np.random.default_rng(4)
    rows = []
    for p in pairs:  # pure measurement noise within a protocol; P2 sits 5 units higher
        level = 10.0 + (5.0 if p["protocol_a"] == "P2" else 0.0)
        for session in (p["session_a"], p["session_b"]):
            rows.append({"subject": p["subject"], "session": session, "pipeline": "ref", "model": "patlak",
                         "region": "WM", "parameter": "Ktrans", "value": level + rng.standard_normal()})
    results = ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=200)
    (metric,) = results["metrics"]
    assert metric["ICC_2_1"] > 0.8
    assert abs(metric["ICC_protocol_centred"]) < 0.15
    assert metric["ICC_protocol_centred_ci_low"] < 0 < metric["ICC_protocol_centred_ci_high"]
    by_protocol = {r["protocol_a"]: r for r in results["by_protocol"]}
    assert set(by_protocol) == {"P1", "P2"} and by_protocol["P2"]["mean"] - by_protocol["P1"]["mean"] > 4
    assert all(abs(r["ICC_2_1"]) < 0.25 for r in by_protocol.values())


def test_cross_site_protocol_changes_are_dropped_without_touching_other_pairs():
    pairs = [
        {"pair_class": "same_protocol", "protocol_a": "A", "protocol_b": "A"},
        {"pair_class": "cross_site", "protocol_a": "A", "protocol_b": "A"},
        {"pair_class": "cross_site", "protocol_a": "B", "protocol_b": "A"},
    ]
    kept, dropped = ss.drop_protocol_changes(pairs)
    assert kept == pairs[:2] and dropped == pairs[2:]


def test_low_kept_fraction_lists_only_ktrans_regions_below_the_cutoff():
    rows = [
        {"subject": "s1", "session": "a", "pipeline": "x", "model": "patlak", "region": "WM",
         "parameter": "Ktrans", "n_voxels": 100, "n_used": 10},
        {"subject": "s1", "session": "a", "pipeline": "x", "model": "patlak", "region": "WM",
         "parameter": "vp", "n_voxels": 100, "n_used": 10},
        {"subject": "s1", "session": "a", "pipeline": "x", "model": "patlak", "region": "GM",
         "parameter": "Ktrans", "n_voxels": 100, "n_used": 50},
    ]
    (low,) = ss.low_kept_fraction(rows, 0.2)
    assert (low["region"], low["kept_fraction"]) == ("WM", 0.1)


def test_verdict_uses_the_preregistered_icc_and_margins():
    pairs = synthetic_pairs(300)
    rows = ss.synthetic_rows(pairs, {"ref": 0.6, "new": 0.2}, change_sd=0.3, seed=2)
    margins = {"icc_diff_margin": 0.05, "rho_age_diff_margin": 0.2}
    for icc in ("pooled", "protocol_centred"):
        results = ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=200,
                             icc=icc, better_arm=margins)
        (contrast,) = results["contrasts"]
        assert contrast["icc_guard"] == icc and contrast["verdict"] == "better"
        assert contrast["ICC_protocol_centred_diff_ci_low"] <= contrast["ICC_protocol_centred_diff"]
    rows = ss.synthetic_rows(pairs, {"ref": 0.6, "new": 0.6}, seed=2)
    (contrast,) = ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=200,
                             icc="protocol_centred", better_arm=margins)["contrasts"]
    assert contrast["verdict"] == "not shown better"
    with pytest.raises(ValueError):
        ss.analyse(rows, pairs, reference_arm="ref", confidence=0.95, n_boot=10, icc="median")


def test_remove_outliers_drops_values_three_sd_from_their_group_only():
    rows = [{"subject": f"s{i}", "session": "a", "pipeline": arm, "model": "patlak", "region": "GM",
             "parameter": "Ktrans", "value": 1.0 + 0.01 * (i % 5)} for i in range(30) for arm in ("x", "y")]
    rows[0]["value"] = 50.0  # arm x, subject s0
    kept, log = ss.remove_outliers(rows, 3.0)
    assert [(o["pipeline"], o["subject"]) for o in log] == [("x", "s0")]
    assert len(kept) == len(rows) - 1 and log[0]["z"] >= 3


def test_combat_removes_a_site_offset_and_scale_but_keeps_subject_order():
    pytest.importorskip("neuroCombat")
    rng = np.random.default_rng(5)
    rows, sessions = [], {}
    for i in range(80):
        site = "A" if i < 40 else "B"
        truth = rng.normal(0.5, 0.1)
        sessions[(f"s{i}", "ses-01")] = {"site": site, "age": 60 + i % 20, "sex": "F" if i % 2 else "M"}
        for region, factor in (("GM", 1.0), ("WM", 0.6)):
            value = truth * factor * (2.0 if site == "B" else 1.0)  # site B reads twice as high
            rows.append({"subject": f"s{i}", "session": "ses-01", "pipeline": "arm", "model": "patlak",
                         "region": region, "parameter": "Ktrans", "value": value * 1e-3})
    sessions[("s0", "ses-01")]["sex"] = ""  # no sex: left out of harmonisation
    out, dropped, estimates = ss.combat_harmonise(rows, sessions, batch="site")
    assert [d["reason"] for d in dropped] == ["age or sex missing"]
    gm = {r["subject"]: r["value"] for r in out if r["region"] == "GM"}
    a = np.array([gm[f"s{i}"] for i in range(1, 40)])
    b = np.array([gm[f"s{i}"] for i in range(40, 80)])
    assert abs(np.median(b) / np.median(a) - 1) < 0.1  # the doubling is gone
    raw = {r["subject"]: r["value"] for r in rows if r["region"] == "GM"}
    order = [f"s{i}" for i in range(40, 80)]
    rank = np.corrcoef(np.argsort(np.argsort([gm[s] for s in order])), np.argsort(np.argsort([raw[s] for s in order])))[0, 1]
    assert rank > 0.95  # subject order survives (age is a kept covariate, so near-ties may swap)
    assert {e["batch"] for e in estimates} == {"A", "B"}


def test_combat_leaves_out_batches_too_small_to_tell_from_their_subject():
    pytest.importorskip("neuroCombat")
    rows, sessions = [], {}
    for i in range(23):
        site = "A" if i < 10 else ("B" if i < 20 else "C")
        sessions[(f"s{i}", "x")] = {"site": site, "age": 70.0, "sex": "F"}
        rows += [{"subject": f"s{i}", "session": "x", "pipeline": "arm", "model": "patlak", "region": r,
                  "parameter": "vp", "value": 0.01 + 0.001 * i} for r in ("GM", "WM")]
    sessions[("s3", "x")]["age"] = 65.0
    out, dropped, _ = ss.combat_harmonise(rows, sessions, batch="site", min_batch_sessions=5)
    assert {d["subject"] for d in dropped} == {"s20", "s21", "s22"}
    assert len(out) == 2 * 20


def test_icc_breakdown_by_site_and_pooled_regions():
    rng = np.random.default_rng(8)
    pairs, rows = [], []
    for i in range(60):
        site = "S1" if i < 30 else "S2"
        subject = f"sub-{i:02d}"
        pairs.append({"subject": subject, "pair_class": "same_protocol", "site_a": site, "site_b": site,
                      "protocol_a": "P", "protocol_b": "P"})
        truth = rng.normal(0, 1.0 if site == "S1" else 0.2)  # S1 subjects differ, S2 subjects do not
        for region, level in (("GM", 10.0), ("WM", 5.0)):
            a, b = level + truth + rng.normal(0, 0.3, 2)
            rows.append({"pair_class": "same_protocol", "arm": "x", "model": "patlak", "region": region,
                         "parameter": "Ktrans", "subject": subject, "first": a, "second": b})
    out = ss.icc_breakdown(rows, pairs, confidence=0.95, n_boot=200)
    by = {(r["site"], r["regions"]): r for r in out}
    assert by[("S1", "GM")]["ICC"] > 0.7 and by[("S2", "GM")]["ICC"] < 0.5
    pooled = by[("all", "GM+WM")]
    assert pooled["n_pairs"] == 60 and pooled["n_points"] == 120
    assert pooled["ICC"] > 0.95  # the 5-unit GM-WM level difference looks like subject spread
    assert pooled["ICC_region_centred"] < pooled["ICC"]
    assert pooled["ICC_ci_low"] <= pooled["ICC"] <= pooled["ICC_ci_high"]


def test_protocol_levels_pool_rare_protocols():
    assert ss.protocol_levels(["A"] * 5 + ["B"] * 2) == ["A"] * 5 + ["pooled"] * 2


def test_bootstrap_strata_pool_small_protocols():
    pairs = [{"protocol_a": "A"}] * 6 + [{"protocol_a": "B"}] * 3 + [{"protocol_a": "C"}] * 2
    assert ss.bootstrap_strata(pairs) == ["A"] * 6 + ["pooled"] * 5
    # a pool still too small joins the largest stratum, so no pair is drawn every time
    pairs = [{"protocol_a": "A"}] * 6 + [{"protocol_a": "B"}] * 7 + [{"protocol_a": "C"}]
    assert ss.bootstrap_strata(pairs) == ["A"] * 6 + ["B"] * 8
    assert len(set(ss.bootstrap_strata([{"protocol_a": "A"}] * 2))) == 1


def test_max_pair_share_flags_one_dominant_pair():
    a = np.zeros(10)
    even = np.array([1.0, -1.0] * 5)
    assert ss.max_pair_share(a, even) == pytest.approx(0.1)
    spike = np.zeros(10)
    spike[3] = 10.0
    assert ss.max_pair_share(a, spike) > 0.8


def test_held_out_is_refused_until_the_prereg_is_complete():
    prereg = json.loads((REPO_ROOT / "project-management/projects/soft-test-retest/prereg.json").read_text())
    ss.require_held_out(prereg)  # the committed pre-registration is complete and signed off
    unsigned = {**prereg, "signed_off": {"by": None, "date": None}}
    with pytest.raises(ts.BlindingError, match="signed_off.by"):
        ss.require_held_out(unsigned)
    used = []
    assert ss.decision(prereg, "confidence", "development", used) == 0.95 or used
    with pytest.raises(ts.BlindingError):
        ss.decision({}, "pairing.min_years", "held_out", [])


def test_selfcheck_passes():
    assert run_softretest.main(["selfcheck"]) == 0


# --------------------------------------------------------------------------- arm derivation


def save(path: Path, data, dtype=np.float32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=dtype), np.diag([2.0, 2.0, 5.0, 1.0])), path)
    return path


def test_derive_arm_uses_the_unmasked_series(tmp_path):
    subject, ses = "sub-100", "ses-01"
    prefix = f"{subject}_{ses}"
    base = tmp_path / "base" / subject / ses
    shape = (8, 8, 4)
    brain = np.zeros(shape)
    brain[2:6, 2:6, :] = 1
    hmc = np.full((*shape, 5), 50.0)          # unmasked: signal everywhere
    bfcz = hmc * brain[..., None]             # masked to the brain
    save(base / f"dce/{prefix}_desc-hmc_DCE.nii.gz", hmc)
    save(base / f"dce/{prefix}_desc-bfcz_DCE.nii.gz", bfcz)
    save(base / f"anat/{prefix}_space-DCEref_T1map.nii", np.full(shape, 1500.0))
    save(base / f"anat/{prefix}_space-DCEref_desc-brain_mask.nii.gz", brain, np.uint8)
    save(base / f"anat/{prefix}_space-DCEref_label-WM_mask.nii.gz", brain, np.uint8)
    aif = np.zeros(shape)
    aif[0, 0, 1] = aif[0, 1, 1] = 1           # outside the brain, like a carotid
    masks = tmp_path / "masks" / subject / ses
    save(masks / "dce/aif_mask.nii", aif, np.uint8)
    (masks / "dce/aif_steady_state.json").write_text(json.dumps({"SteadyStateEndTimeIndex": 2}))
    sessions = tmp_path / "s.txt"
    sessions.write_text(f"{subject}/{ses}\nsub-404/ses-01\n")
    out = tmp_path / "arm"

    assert derive_arm.main([
        "--arm", "test", "--base-run", str(tmp_path / "base"), "--mask-root", str(tmp_path / "masks"),
        "--mask-pattern", "dce/aif_mask.nii", "--steady-state-pattern", "dce/aif_steady_state.json",
        "--baseline-offset", "1", "--sessions", str(sessions), "--out", str(out),
    ]) == 0
    with open(out / "derive_manifest.tsv", newline="") as handle:
        rows = {r["subject"]: r for r in csv.DictReader(handle, delimiter="\t")}
    assert rows[subject]["status"] == "ok" and rows[subject]["aif_voxels"] == "2"
    assert rows[subject]["baseline_end"] == "3"
    assert rows["sub-404"]["status"] == "skipped"
    arm_session = out / subject / ses
    assert (arm_session / f"dce/{prefix}_desc-hmc_DCE.nii.gz").is_symlink()
    assert not (arm_session / f"dce/{prefix}_desc-bfcz_DCE.nii.gz").exists()
    aif_t1 = np.asarray(nib.load(str(arm_session / f"dce/{prefix}_label-AIF_T1map.nii.gz")).dataobj)
    assert aif_t1[0, 0, 1] == 1500.0 and aif_t1[3, 3, 1] == 0.0

    # the same mask against the brain-masked series is refused, nothing written
    out2 = tmp_path / "arm2"
    derive_arm.main([
        "--arm", "masked", "--base-run", str(tmp_path / "base"), "--mask-root", str(tmp_path / "masks"),
        "--mask-pattern", "dce/aif_mask.nii", "--dynamic-pattern", "dce/*_desc-bfcz_DCE.nii*",
        "--sessions", str(sessions), "--out", str(out2),
    ])
    with open(out2 / "derive_manifest.tsv", newline="") as handle:
        assert next(csv.DictReader(handle, delimiter="\t"))["status"] == "needs_dceprep"
    assert not (out2 / subject).exists()


def test_derive_arm_refuses_an_output_inside_the_base_run(tmp_path):
    (tmp_path / "base").mkdir()
    sessions = tmp_path / "s.txt"
    sessions.write_text("")
    with pytest.raises(SystemExit):
        derive_arm.main(["--arm", "x", "--base-run", str(tmp_path / "base"), "--mask-pattern", "m",
                         "--sessions", str(sessions), "--out", str(tmp_path / "base" / "arm")])
