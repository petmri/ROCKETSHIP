# Blood-T1 arms: analysis (soft test-retest)

The arms are built and fitted by `run_softretest_blood_t1.py` (repo root) and
`run_testretest_fits.py --session-overrides`; collected and analysed with `run_softretest.py`
(contrasts against `ss-square_fitness-baseline`). These scripts read the results. Paths default to
the network drive (`SOFTRETEST_ROOT`). Results: eLabFTW `softretest/blood-t1-2026-12-04`.

- `plot_blood_t1.py [<report> [<blood_t1 tables> [<out>]]]`: ICC and contrasts per arm, region and
  parameter; figures `blood_t1_icc.png` and `blood_t1_visits.png`.
- `compensation.py [<tables>]`: splits log Ktrans and vp into the alternative arm's value and the
  effect of the measured blood T1, within and between subjects.
- `blood_vs_wm_t1.py [<arm>]`: does the measured blood T1 follow white-matter T1 (a whole-map
  flip-angle error)?
