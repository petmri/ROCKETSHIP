# Ktrans / vp ICC trade-off (soft test-retest, experiment 38 arms)

Why do the AIF arms that raise Ktrans ICC lower vp ICC, and does that mean Ktrans got more
accurate? These scripts answer it from the experiment 38 fits, tables and report, plus a
simulation. Results and interpretation are in eLabFTW (`softretest/ktrans-vp-tradeoff-2026-12-04`).

## Paths

From environment variables, defaulting to the network drive (`common.py`):

| Variable | Default | What |
|---|---|---|
| `SOFTRETEST_ROOT` | `/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/rocketship-softretest` | fits, inputs, tables, report |
| `SOFTRETEST_TRADEOFF_AIF` | `~/scratch/softretest/tradeoff/aif` | per-session AIF and tissue curves (intermediate) |
| `SOFTRETEST_TRADEOFF_OUT` | `<ROOT>/soft/reports/2026-12-04_ktrans_vp_tradeoff` | result tables and figures |

Inputs read under `ROOT`: `fits/<arm>`, `inputs/<arm>`, `soft/tables_merged_7arms`,
`soft/tables_merged_7arms_nofloor` (`run_softretest.py collect --ktrans-floor none`),
`soft/reports/2026-12-03_pooled_merged/combat_z3_refit_7arms`, `soft/pairs_merged.tsv`,
`soft/lists/merged_pairs.txt`.

## Order

Run with the ROCKETSHIP environment (`.venv/bin/python`); printed tables go to stdout.

1. `extract_aif.py [workers]`: ROCKETSHIP Stage A+B (no voxel fits) with each fit's own
   `run_config.json`; saves the fitted and raw AIF and the GM and WM mean tissue curves. About 4 s
   per session.
2. `icc_decomposition.py`: ICC split into between- and within-subject SD; AIF features per session
   (`session_features.csv`); arm-vs-reference shifts.
3. `vessel_probe.py [workers]` then `probe_correction.py`: Ktrans/vp (rho) in vessel voxels, where
   true Ktrans is 0, and the ICC of Ktrans - rho*vp (`vessel_probe.csv`).
4. `estimators.py`: the Ktrans floor's coupling of vp to Ktrans, ICC by regional estimator (log and
   linear), the heavy tail of vp.
5. `curves.py`: repeatability of AIF and tissue curve features and their (co)variance budgets.
6. `error_budget.py`: tissue-anchored AIF error, split into the part stable within a subject and
   the part that changes between visits (`error_budget.csv`).
7. `sim_tradeoff.py` (scenarios) and `sim_budget_arms.py` (arms with the measured budgets,
   `sim_budget_arms.csv`).
8. `plot_tradeoff.py`: `figures/tradeoff_error_budget.png`, `figures/tradeoff_simulation.png`.
