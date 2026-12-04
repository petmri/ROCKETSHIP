# Soft Test-Retest on Routine Repeat Scans (USC-PPG)

## Goal
A standing tool for judging any change to DCE processing (an AIF method, a preprocessing
option, a fit setting) by how repeatable it makes Ktrans and vp across routine repeat scans.
It turns "this AIF looks better" into "this AIF lowers the measurement variance of
white-matter Ktrans by X, without flattening real differences between subjects".

It complements the same-day test-retest study (`../test-retest-validation/`), which has
two scans days apart on RIDER and QIN. Here the scans are routine repeat visits of the
USC-PPG cohort, a median of about two years apart, sometimes at another site.

## Where the work lives
- **This folder (git, ROCKETSHIP branch `testretest-3rater`)**: this plan, `prereg.json`,
  the run configs, and the USC-PPG session-table adapter.
- **Code**: `python/repeatability.py` (statistics, shared with the same-day study),
  `python/softretest_study.py` (pairing, split, analysis, report),
  `run_softretest_derive_arm.py` (one AIF arm from a base run), `run_testretest_fits.py`
  (fits, shared), `run_softretest.py` (pairs, collect, analyse, selfcheck).
- **`bids_ppg/derivatives/rocketship-softretest/` on the USC-PPG share**: arm inputs, fits,
  tables, reports, and everything that names a subject. Subject IDs never go in git.
- **AutoAIF** (`docs/data_inventory.md`, `tools/`): the USC-PPG session inventory and case
  lists this study reads. AIF methods to compare come from AutoAIF; the AIF-error project
  that will use this tool is AutoAIF `docs/population_aif_shrinkage.md`.
- **Results and decisions**: eLabFTW (team VELA), Project "USC-PPG soft test-retest".

## What changes when the scans are years apart
Within-subject difference = measurement error + **real change** (ageing, disease,
treatment) + acquisition change (site, scanner software, protocol, contrast agent).

1. **Compare arms by the paired difference in within-subject variance**,
   `wSD²(arm) − wSD²(reference)`, on the same pairs. Every arm is fitted to the same scans,
   so the real change is shared and its variance cancels in the difference. It does not
   cancel in the ratio `wSD(arm)/wSD(reference)`, which it pulls toward 1; the ratio is
   reported but is not the decision statistic.
2. **Remove the mean change before computing wSD** (`wSD_centered`). A cohort-wide drift is
   not measurement error. The mean change per year is reported separately; an arm that
   moves it is suspect.
3. **Guard against flattening.** An arm can lower wSD by making all subjects alike (one
   population AIF for everyone is the extreme). Every arm also reports ICC(2,1) and the
   first session's Spearman correlation with age, and contrasts report `ICC_diff` and
   `rho_age_diff` with intervals. A "better" arm must not lose either.
4. **Pair classes are kept apart.** `same_protocol`: consecutive sessions at the same site
   with the same protocol, the soft test-retest proper. `cross_site`: consecutive sessions at
   different sites, a site-reproducibility check (97 USC-PPG subjects have one). By default a
   pair whose contrast agent (relaxivity) changed is dropped.
5. **Tune on development subjects, report on held-out.** Subjects are split once, per
   first-session protocol. `analyse --mode development` reads only development pairs and is
   for choosing arms. `--mode held_out` is refused until `prereg.json` is complete and
   signed off.
6. **Regional values follow DCEPrep's rule.** A region (GM or WM label ∩ brain mask) is
   summarised by the median over its voxels whose Ktrans is above 1e-5 /min
   (`KTRANS_MIN_THRESHOLD` in DCEPrep `utils/constants.py`, used by `case_report.py` and
   `population_report.py`); vp is the median over the same voxels. Voxels pinned at the
   fit's floor otherwise set the median: with every voxel, WM Ktrans sat at the floor in a
   third of sessions. `collect --ktrans-floor none` gives the all-voxel median. `n_used` in
   `roi_medians.csv` counts the voxels each median is over.
7. **Protocol level is not between-subject spread.** GE10 and SIE16 differ in mean Ktrans and
   vp, so a pooled ICC counts the vendor offset as reliable subject differences. Each metric
   also reports `ICC_protocol_centred` (every session centred on its protocol's mean) and
   `by_protocol.csv` gives ICC(2,1) within each first-session protocol.

Intervals are percentile bootstraps over subjects, stratified by first-session protocol;
strata with fewer than 5 pairs are pooled, because a stratum of one pair is drawn in every
resample and its variability never enters the interval. Every metric reports
`max_pair_share`, the largest single pair's share of the squared within-subject
differences, and the report lists results where one pair holds more than half. All
contrasts use only subjects every compared arm has.

**Exploratory pooled mode** (`analyse --mode pooled`, not pre-registered): development and
held-out pairs together, with the lab's handling set on the command line. `--harmonise
combat` follows in-house_toolbox's pipeline paper: log(value + 0.1) in display units,
neuroCombat (parametric empirical Bayes), batch = site, age and sex as covariates
(`--sessions-table`, `--participants`), one fit per arm and parameter; sites with under 5
sessions are left out. `--outlier-z 3` is the lab's 3-SD rule, after harmonisation;
`--outlier-refit` flags outliers on a first ComBat fit and refits without them, needed when
a failed fit sits far above everything else. `--max-displacement-mm` and `--min-aif-r2`
override the exclusions. neuroCombat and pandas are imported only for `--harmonise combat`.

## Arms
An **arm** is one processing variant fitted to the same scans. AIF arms share the base run's
preprocessing (`dceprep-multihance_fix`) and differ only in the AIF mask, and optionally the
baseline end: `run_softretest_derive_arm.py` links the base files and writes the arm's mask
and AIF T1 map. Fits read the motion-corrected, **unmasked** series `desc-hmc_DCE`, so an
AIF anywhere in the field of view has signal. The production fits used the brain-or-AIF-masked,
bias-corrected, z-normalized `desc-bfcz_DCE`. Both corrections are one multiplier per voxel, the
same in every frame, and cancel in the per-voxel signal-to-R1 conversion: refitting from
`desc-bfcz_DCE` gives the same regional Ktrans and vp (experiment 38). The one difference is the
AIF SNR filter, which is skipped on the masked series (its corner noise box is zero).
The reference is the same fit with the production AIF mask.

Fit settings follow the production run where the Python pipeline has the same setting
(`softretest_run_config.json`): fitted AIF, Patlak, first frame dropped, AIF SNR filter 1,
hematocrit 0.45, AIF T1 from the T1 map, relaxivity from the raw sidecar.

| Arm | AIF mask | Config | Status |
|---|---|---|---|
| `autoaif-top20` (reference) | production `desc-AIFtopvoxels_mask` (always top 20; AutoAIF bug, petmri/AutoAIF#12) | fitted AIF | development run |
| `autoaif-top20-rawaif` | same | `aif_mode: raw` | development run |
| `autoaif-fixed` | production float mask re-selected with the PR #12 rule (top 20 only if all > 0.9, else top 5) | fitted | to build |
| `ss-top20`, `ss-square`, `ss-square_fitness` | AutoAIF `steady_state` branch (1dc5b0e), SWA weights `AI_training/weights/cosine_swa/model_weight_huber1_swa.weights.h5`, inference on `desc-hmc_DCE`, one arm per `--roi_method` | fitted | development run |
| `ss-square_fitness-baseline` | `ss-square_fitness` mask plus AutoAIF's predicted baseline end (`_steady_state.json`, 0-based, `--baseline-offset 1`) | fitted | development run |
| `manual` | `dceprep-manualAIF*` masks, where they exist | fitted | to build; check the grid |

AutoAIF masks come from `run_autoaif_masks.py` (this folder), which calls AutoAIF's own
`main_vif.py --mode inference` per session and method into `autoaif/<weights>/<method>/`.
AutoAIF runs from a separate checkout with its own uv environment
(`~/Code/AutoAIF-steady_state/.venv`, TensorFlow 2.22). The RTX 5090 (compute 12.0) has no
prebuilt TensorFlow kernels, so set `CUDA_CACHE_MAXSIZE=4294967296` to keep the JIT-compiled
ones. About 29 s per session and method, 14 s of it prediction.

**Blood-T1 arms** (2026-12-04) refit the `ss-square_fitness-baseline` inputs with a different
blood T1, or AIF amplitude, per session: `run_softretest_blood_t1.py tables` (arms `sqfb-bt1-fixed`,
`-roimedian`, `-shrink-phys`, `-shrink-data`, `-outlier`, `-sexhct`, `-subjmean`; definitions in its
docstring) and `run_softretest_blood_t1.py scale` (`sqfb-bt1-ampnorm`, from the Stage-B
`cp_tail_mean_mM` of a refit of the measured arm, `sqfb-bt1-measured`). The tables go to
`run_testretest_fits.py --session-overrides`. Analysis scripts: `blood_t1/` (README there).

**Ktrans/vp trade-off** (2026-12-04): `tradeoff/` (README there) asks why the arms that raise Ktrans
ICC lower vp ICC, from the experiment 38 fits plus a simulation: ICC decomposition, a vessel probe
(Ktrans/vp where true Ktrans is 0), the Ktrans-floor coupling, a tissue-anchored AIF error budget
and simulated arms with the measured budgets.

Processing arms (preprocessing options, fit settings) use `run_testretest_fits.py` with
another config, or `run_testretest_processing_variance.py`; preprocessing variants need their
own DCEPrep run as the base.

**Leakage.** The `steady_state` weights were trained on USC-PPG manual masks. Compare
AutoAIF arms on subjects outside that training set as well as on all subjects
(`AI_training/weights/cosine_swa/test_set.txt` lists the network's test split).

## Data (2026-11-30)
- Sessions: AutoAIF case list `analyzable` (893 sessions). Session table from
  `build_session_table_uscppg.py`: subject, session, days since the subject's first session,
  site, protocol, age, relaxivity. No absolute dates.
- Pairs with the placeholder rules (0.25–3 years, no agent change): **91 same_protocol**
  (SIE16 53, GE10 37, GE16 1) and **53 cross_site**. Median interval 2.0 and 2.2 years.
  35 candidate pairs fell outside the interval window, 28 changed agent, and 7 changed
  protocol at the same site (`pairs_log.tsv`).
- Split (placeholder, half): 42 + 27 development, 49 + 26 held-out pairs.
- CCIR (SIE08) has no repeat sessions, so it contributes nothing here.

## Running it
```bash
# session table and pairs (metadata only)
python project-management/projects/soft-test-retest/build_session_table_uscppg.py \
  --inventory $BIDS/derivatives/autoaif-population/inventory/session_inventory.tsv \
  --out $SOFT/soft/session_table.tsv
python run_softretest.py pairs --sessions-table $SOFT/soft/session_table.tsv \
  --eligible $BIDS/derivatives/autoaif-population/case_lists/case_lists.json:analyzable \
  --out $SOFT/soft/pairs.tsv
# one AIF arm, then its fit (commit first: the fit runner refuses a dirty checkout)
python run_softretest_derive_arm.py --arm autoaif-top20 \
  --base-run $BIDS/derivatives/dceprep-multihance_fix \
  --mask-pattern 'dce/*_desc-AIFtopvoxels_mask.nii*' \
  --sessions $SOFT/soft/lists/<list>.txt --out $SOFT/inputs/autoaif-top20
python run_testretest_fits.py --dceprep-run $SOFT/inputs/autoaif-top20 \
  --staged-root $BIDS/sourcedata/raw --output-root $SOFT/fits/autoaif-top20 \
  --config project-management/projects/soft-test-retest/softretest_run_config.json \
  --sessions-file $SOFT/soft/lists/<list>.txt
# tables and the development analysis
python run_softretest.py collect --out $SOFT/soft/tables \
  --arm autoaif-top20=$SOFT/fits/autoaif-top20=$SOFT/inputs/autoaif-top20 --arm ...
python run_softretest.py analyse --mode development --tables $SOFT/soft/tables \
  --pairs $SOFT/soft/pairs.tsv --reference-arm autoaif-top20 --out $SOFT/soft/reports/<date>
```
`$BIDS` = `/media/network_mriphysics/USC-PPG/bids_ppg`, `$SOFT` =
`$BIDS/derivatives/rocketship-softretest`. A session fits in about 8 s on the RTX 5090.

## Decisions for `prereg.json` (before held_out)
Decided 2026-12-01 (recorded in `prereg.json`; eLabFTW decision entry
`softretest/decision-prereg-2026-12-01`):
- Regional value: DCEPrep's floor rule (`regional_value.ktrans_floor` 1e-5). Regions whose
  Ktrans median uses under 20% of their voxels are listed in the report, not excluded.
- ICC: `protocol_centred`, for the flattening guard and for reading repeatability.
- Primary endpoint: Patlak GM Ktrans, `same_protocol`.
- `cross_site` keeps only pairs with the same protocol in both sessions
  (`pairing.allow_cross_site_protocol_change` false). Applied when the analysis reads the
  pairs, so the subject split is unchanged.

Proposed 2026-12-01 and filled in `prereg.json`, awaiting review and sign-off (only
`signed_off.by` and `date` are null, so held_out is still refused):
- Reference arm `autoaif-top20` (the production mask).
- Pairing window 0.25–3 years and contrast-agent changes dropped: the rules the pair table
  and the development split were built with.
- Exclusions: `max_displacement_mm` 3 (5 of 129 development sessions; the median is
  0.91 mm). `min_aif_fit_r2_adj` and `min_qof_reliable_fraction` `not_applied`: a failed AIF
  fit would drop the pair from every arm and hide the arm's failures (a 0.8 cutoff drops
  16–32 sessions per arm), and no region's QoF-reliable fraction is below 0.5.
- Split 0.5 with seed 20261130, the split already used; anything else re-splits subjects.
- `confidence` 0.95.
- `better_arm` margins 0.10 for the protocol-centred ICC difference and for the rho_age
  difference. Not derived from data; development ICC intervals are about ±0.3 wide.

With these rules on development pairs (a code check, not a logged result) no arm is
`better` on the primary endpoint: no wSD² difference interval lies below 0.

## Status
- 2026-11-30: code and tests (71 passing). Smoke run (82a0125, 1a10781) on six development
  pairs (`soft/lists/smoke_pairs.txt`) with six arms: `autoaif-top20`, `autoaif-top20-rawaif`,
  `ss-top20`, `ss-square`, `ss-square_fitness`, `ss-square_fitness-baseline`. All 12 sessions
  derived and fitted in every arm. Report: `soft/reports/2026-11-30_smoke_steady_state`. It
  checked the plumbing only; six pairs give no result. One thing to watch: with AutoAIF's
  predicted baseline end (0-based frames 2–4, so 3–5 in ROCKETSHIP), the median AIF-fit
  adjusted R² was 0.90, against 0.97 for the same mask with ROCKETSHIP's own baseline
  detection.
- 2026-11-30: development run on all 69 development pairs (129 sessions; 42
  `same_protocol`, 27 `cross_site`), the same six arms. AutoAIF inference (387 masks),
  derivation and fits all succeeded (fits at f9ed4bb; each arm's 12 smoke sessions were
  kept from the smoke run, with no fit-code change since). Analysis at c2e2763 (pooled strata):
  `soft/reports/2026-11-30_development_r2`; the first report, `2026-11-30_development`,
  had falsely narrow cross-site intervals and is superseded. Development only, for choosing
  arms. Results and reading are in eLabFTW (experiment 34). In short:
  no arm changes Ktrans measurement variance measurably. The `steady_state` masks raise GM
  Ktrans ICC, but `square_fitness` adds vp variance. The predicted baseline end equals
  ROCKETSHIP's own `tv` detection in 117 of 129 sessions, so that arm is almost its parent.
  Cross-site results are driven by one pair.
- 2026-12-01: r3 of the development analysis with DCEPrep's regional rule (method point 6)
  and protocol-level ICCs (point 7), at 1df7bd1: tables `soft/tables_dceprep-rule`, report
  `soft/reports/2026-12-01_development_r3`; r2 is superseded. Results in eLabFTW experiment 34.
  In short: no Ktrans median is at the floor any more, and the r2 findings that
  `square_fitness` adds vp variance and significantly raises GM Ktrans ICC do not hold under
  the rule. Much of every pooled ICC is the GE10/SIE16 offset; within a protocol, Ktrans ICC
  is about 0–0.13 with the production mask and 0.1–0.36 with the `steady_state` masks.
  `ss-top20` lowers WM vp variance on same-protocol pairs.
- 2026-12-01: pre-registration signed off (Samuel Barnes; 25735a5) and the held-out run made
  at that commit: 129 held-out sessions, six arms, `soft/tables_final`,
  `soft/reports/2026-12-01_held_out`; eLabFTW experiment 36. Primary endpoint (Patlak GM
  Ktrans, same_protocol, 42 pairs per contrast): no arm is shown better than `autoaif-top20`;
  every wSD² difference interval includes 0. Within-protocol Ktrans ICC is near 0 in every arm.
  Run notes: one session fails Stage A in four arms (the SNR filter removes the whole AIF
  mask); one held-out pair has no age, so rho_age was not computed; in the run script each
  fit step ends in `| tail -1`, so a failed fit does not stop the script (the failure shows in
  the fit counts and in collect_problems.txt).
- 2026-12-02: experiment 36 marked Done. Too few subjects for a held-out split, and single
  extreme values dominated it, so the pairs were pooled for an exploratory analysis with the
  lab's ComBat and 3-SD rule (4135a94, f76bae7; `soft/reports/2026-12-02_pooled/`; eLabFTW
  experiment 37). Motion > 3 mm removes pairs that change about twice as much; the 2 mm and
  AIF-fit R² cuts lose data without gain. With ComBat, 3-SD outliers and refit, no arm changes
  Ktrans variance between visits; GM Ktrans ICC is 0.12 with the production mask and
  0.20–0.27 with the steady_state masks (differences include 0). square_fitness masks add GM
  vp variance.
- 2026-12-02: `icc_breakdown.csv` (ICC by site; GM and WM pooled as separate rows) added at
  eaefda8 (its region-centred columns were later removed); main pooled variant rerun as
  `combat_z3_refit_v2` (experiment 37). Ktrans does not repeat at the GE10 site (BANNER, 37
  of 79 pairs) with any AIF; it reaches ICC 0.27–0.43 at USCINI (SIE16). vp is the reverse.
- 2026-12-03: USCINI and USCSTEVENS are two DICOM institution names for the same Siemens
  Prisma scanners and DCE protocol (sidecar DeviceSerialNumber), so they are merged as `USC`
  (`build_session_table_uscppg.py --site-alias`): `soft/session_table_merged.tsv`,
  `soft/pairs_merged.tsv`. Siemens same_protocol pairs go from 53 to 80; SIE10→SIE16 and
  GE→Siemens changes stay excluded. `icc_breakdown` no longer reports a region-centred ICC: the
  GM–WM difference is physiological.
