"""Simulated arms with the AIF error budgets measured by error_budget.py (sim_tradeoff.py model):
200 replicates of 100 subjects, the same subjects across arms. Writes <OUT>/sim_budget_arms.csv.

Truth: subject Ktrans and vp spread 0.15 (log SD); plasma level between 0.13, within 0.11; tissue input
dispersed (mean transit 10 s, varying 0.3 log SD between and within subjects). AIF errors (log SD):
s = amplitude, p = first-pass gain; _sub stable within a subject, _vis changing between visits.

    python sim_budget_arms.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_tradeoff as S  # noqa: E402
from common import OUT  # noqa: E402

TR = dict(S.TRUTH, K_sd=0.15, vp_sd=0.15, a_sub=0.13, a_vis=0.11, drift=1.0e-3, noise=4e-4, mtt=10.0, mtt_sub=0.3, mtt_vis=0.3)
ARMS = {
    "reference": dict(s_sub=0.02, s_vis=0.20, p_sub=0.13, p_vis=0.16),
    "ss-square": dict(s_sub=0.09, s_vis=0.17, p_sub=0.08, p_vis=0.21),
    "ss-square_fitness-baseline": dict(s_sub=0.07, s_vis=0.20, p_sub=0.08, p_vis=0.25),
}

if __name__ == "__main__":
    rows = []
    for rep in range(200):
        for k, a in ARMS.items():
            o = S.simulate(a, n=100, truth=TR, seed=1000 + rep)
            rows.append(dict(rep=rep, arm=k, K_icc=o["K"]["icc"], vp_icc=o["vp"]["icc"], K_r_true=o["K"]["acc_r"],
                             vp_r_true=o["vp"]["acc_r"], Kc_icc=o["Kc_icc"], Kc_r_true=o["Kc_r_true"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sim_budget_arms.csv", "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")
