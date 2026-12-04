"""Simulated test-retest of Patlak Ktrans and vp under different AIF error structures.

Question: when an AIF choice raises Ktrans ICC and lowers vp ICC, is Ktrans more accurate?

Model (per subject j, visit v; logs are natural):
  truth      K_j, vp_j lognormal (subject), small visit change.
  plasma     cp_true = a_jv * Parker(first-pass gain g_jv); a, g have subject and visit parts
             (dose per blood volume, cardiac output, injection).
  tissue     Ct = vp cp_true + K int(cp_true) + white noise + linear drift (session-level).
  measured   cp_meas = s_jv * [p_jv * first-pass part + tail part] of cp_true
             log s = u_s + e_s  (amplitude: partial volume, T1, B1; subject-stable u, session e)
             log p = u_p + e_p  (first-pass distortion: saturation, inflow, partial volume of the peak)
  fit        Patlak by linear least squares on the frames (same frames for AIF and tissue).

An "arm" is a set of AIF error SDs. Outputs: ICC(2,1) of K and vp, between/within SDs,
and accuracy: correlation of the subject-mean estimate with the subject's true value, and
the within-subject error SD.

    python sim_tradeoff.py
"""
import numpy as np

FRAME_S, N_FRAMES, ARRIVAL_S, HCT = 15.36, 63, 60.0, 0.45
DT = FRAME_S / 64
t_fine = np.arange(0, FRAME_S * N_FRAMES, DT)
t_min = (np.arange(N_FRAMES) + 0.5) * FRAME_S / 60
SKIP = 1  # first frame dropped (start_t 2)


def parker_parts(tt):
    tm = (tt - ARRIVAL_S) / 60.0
    A1, A2, T1, T2, s1, s2 = 0.809, 0.330, 0.17046, 0.365, 0.0563, 0.132
    alpha, beta, s, tau = 1.050, 0.1685, 38.078, 0.483
    gauss = (A1 / (s1 * np.sqrt(2 * np.pi)) * np.exp(-(tm - T1) ** 2 / (2 * s1 ** 2))
             + A2 / (s2 * np.sqrt(2 * np.pi)) * np.exp(-(tm - T2) ** 2 / (2 * s2 ** 2)))
    tail = alpha * np.exp(-beta * tm) / (1 + np.exp(-s * (tm - tau)))
    gauss[tt < ARRIVAL_S] = 0; tail[tt < ARRIVAL_S] = 0
    return gauss / (1 - HCT), tail / (1 - HCT)


GAUSS_F, TAIL_F = parker_parts(t_fine)
n_sub = int(round(FRAME_S / DT))


def frames(c):
    return c[: N_FRAMES * n_sub].reshape(N_FRAMES, -1).mean(1)


def cumint_fine(c):
    return np.cumsum(c) * DT / 60.0  # mM min


def cumtrapz(y, t):
    out = np.zeros_like(y); out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t)); return out


def icc21(a, b):
    x = np.c_[a, b]; n, k = x.shape; gm = x.mean()
    msr = k * np.sum((x.mean(1) - gm) ** 2) / (n - 1); msc = n * np.sum((x.mean(0) - gm) ** 2) / (k - 1)
    mse = np.sum((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


TRUTH = dict(K_med=0.55e-3, K_sd=0.30, vp_med=0.012, vp_sd=0.30, visit_sd=0.05,
             a_sub=0.15, a_vis=0.08, g_sub=0.15, g_vis=0.15,
             noise=2e-4, drift=6e-4,  # mM per frame, mM over the scan (session SD)
             mtt=0.0, mtt_sub=0.0, mtt_vis=0.0)  # s: dispersion of the tissue's input relative to the AIF


def disperse(c, mtt):
    if mtt <= 0:
        return c
    h = np.exp(-np.arange(0, 8 * mtt, DT) / mtt)
    return np.convolve(c, h / h.sum())[: len(c)]


def simulate(arm, n=2000, seed=0, truth=TRUTH):
    rng = np.random.default_rng(seed)
    tr = truth
    K = tr["K_med"] * np.exp(tr["K_sd"] * rng.standard_normal(n))
    vp = tr["vp_med"] * np.exp(tr["vp_sd"] * rng.standard_normal(n))
    u = {k: arm.get(k + "_sub", 0.0) * rng.standard_normal(n) for k in ("s", "p")}
    a_u, g_u = tr["a_sub"] * rng.standard_normal(n), tr["g_sub"] * rng.standard_normal(n)
    mtt_u = tr["mtt_sub"] * rng.standard_normal(n)
    est = {"K": np.zeros((n, 2)), "vp": np.zeros((n, 2)), "rho": np.zeros((n, 2))}
    true_v = {"K": np.zeros((n, 2)), "vp": np.zeros((n, 2))}
    for v in range(2):
        Kv = K * np.exp(tr["visit_sd"] * rng.standard_normal(n)); vpv = vp * np.exp(tr["visit_sd"] * rng.standard_normal(n))
        a = np.exp(a_u + tr["a_vis"] * rng.standard_normal(n)); g = np.exp(g_u + tr["g_vis"] * rng.standard_normal(n))
        s = np.exp(u["s"] + arm.get("s_vis", 0.0) * rng.standard_normal(n)) * (vpv / tr["vp_med"]) ** arm.get("s_vp", 0.0)
        p_vp = (vpv / tr["vp_med"]) ** arm.get("p_vp", 0.0)  # first-pass coupled to blood volume (partial volume)
        p = np.exp(u["p"] + arm.get("p_vis", 0.0) * rng.standard_normal(n)) * p_vp
        drift = tr["drift"] * rng.standard_normal(n)
        G, T = frames(GAUSS_F), frames(TAIL_F)
        If_G, If_T = frames(cumint_fine(GAUSS_F)), frames(cumint_fine(TAIL_F))
        mtt = tr["mtt"] * np.exp(mtt_u + tr["mtt_vis"] * rng.standard_normal(n))
        for j in range(n):
            if tr["mtt"] > 0:
                fine = disperse(a[j] * (g[j] * GAUSS_F + TAIL_F), mtt[j])
                cp, Icp = frames(fine), frames(cumint_fine(fine))
            else:
                cp = a[j] * (g[j] * G + T)
                Icp = a[j] * (g[j] * If_G + If_T)
            ct = vpv[j] * cp + Kv[j] * Icp + tr["noise"] * rng.standard_normal(N_FRAMES) + drift[j] * t_min / t_min[-1]
            cm = s[j] * a[j] * (p[j] * g[j] * G + T)
            X = np.c_[cm, cumtrapz(cm, t_min)][SKIP:]
            b = np.linalg.lstsq(X, ct[SKIP:], rcond=None)[0]
            est["vp"][j, v], est["K"][j, v] = b
            bv = np.linalg.lstsq(X, cp[SKIP:], rcond=None)[0]
            est["rho"][j, v] = bv[1] / bv[0]
        true_v["K"][:, v], true_v["vp"][:, v] = Kv, vpv
    out = {}
    for par in ("K", "vp"):
        e, tv = est[par], true_v[par]
        sdw = np.sqrt(np.mean((e[:, 0] - e[:, 1]) ** 2) / 2); m = e.mean(1)
        sdb = np.sqrt(max(np.var(m, ddof=1) - sdw ** 2 / 2, 0))
        out[par] = dict(icc=icc21(e[:, 0], e[:, 1]), sd_b=sdb, sd_w=sdw,
                        acc_r=np.corrcoef(m, tv.mean(1))[0, 1],            # subject-level validity
                        err_sd=np.std((e - tv).ravel()),                     # total error vs truth
                        bias=np.median(e / tv) - 1)
    out["r_K_vp"] = np.corrcoef(est["K"].mean(1), est["vp"].mean(1))[0, 1]
    out["rho_med"] = float(np.median(est["rho"])); out["rho_icc"] = icc21(est["rho"][:, 0], est["rho"][:, 1])
    kc = est["K"] - est["rho"] * est["vp"]
    out["Kc_icc"] = icc21(kc[:, 0], kc[:, 1]); out["Kc_r_true"] = np.corrcoef(kc.mean(1), true_v["K"].mean(1))[0, 1]
    out["est"], out["true"] = est, true_v
    return out


def show(name, o):
    K, V = o["K"], o["vp"]
    print(f"{name:34s} K: ICC {K['icc']:5.2f} sd_b {1e3*K['sd_b']:.3f} sd_w {1e3*K['sd_w']:.3f} r_true {K['acc_r']:4.2f} err {1e3*K['err_sd']:.3f} | "
          f"vp: ICC {V['icc']:5.2f} sd_b {V['sd_b']:.4f} sd_w {V['sd_w']:.4f} r_true {V['acc_r']:4.2f} | r(K,vp) {o['r_K_vp']:+.2f} "
          f"| rho {o['rho_med']:+.4f} ICC {o['rho_icc']:.2f} | K-rho*vp ICC {o['Kc_icc']:.2f} r_true {o['Kc_r_true']:.2f}")


if __name__ == "__main__":
    ARMS = {
        "perfect AIF": {},
        "amplitude noise, session": dict(s_vis=0.25),
        "amplitude error, subject-stable": dict(s_sub=0.25),
        "first-pass noise, session": dict(p_vis=0.30),
        "first-pass error, subject-stable": dict(p_sub=0.30),
    }
    for name, arm in ARMS.items():
        show(name, simulate(arm, n=1000))
