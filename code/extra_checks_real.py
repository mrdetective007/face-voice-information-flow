"""Descriptive/robustness extras on the real per-actor results (no new JIDT calls). usage: python extra_checks_real.py RESULTS_DIR
Writes <dir>/extra_checks.json.  NOTE: the asymmetry statistics here are POST-HOC / exploratory (PREREG v1.5, E-1)."""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import group_stats as G
from stats_utils import signflip_pvalue
d = sys.argv[1]
cal = json.load(open(os.path.join(d, "calibration.json"))); lags = np.array(cal["lags"])
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "actor_*.pkl")))]; A = len(R)
cor = lambda r, c: G.corrected(r[c]["obs"], r[c]["sur"])
Dm = np.array([cor(r, "all") for r in R]); Dx = np.array([cor(r, "mm") for r in R]); Dt = Dm - Dx
obs = np.array([r["all"]["obs"] for r in R]); sm = np.array([r["all"]["sur"].mean(0) for r in R])
ip = int(np.where(lags == -3)[0][0]); out = {}
out["peak_lag_minus3"] = dict(obs_mean=float(obs[:, ip].mean()), surrogate_mean=float(sm[:, ip].mean()), D_mean=float(Dm[:, ip].mean()),
                              n_actors_positive=int((Dm[:, ip] > 0).sum()), D_min=float(Dm[:, ip].min()), D_median=float(np.median(Dm[:, ip])), D_max=float(Dm[:, ip].max()),
                              dz=float(Dm[:, ip].mean() / Dm[:, ip].std(ddof=1)))
out["per_actor_peak_lag_counts"] = {int(k): int(v) for k, v in zip(*np.unique(lags[Dm.argmax(1)], return_counts=True))}
out["min_actors_positive_over_lags"] = int((Dm > 0).sum(0).min())
def asym(M, lo=None):
    sel_n, sel_p = (lags < 0), (lags > 0)
    if lo is not None: sel_n, sel_p = (lags < 0) & (lags >= -lo), (lags > 0) & (lags <= lo)
    a = np.array([m[sel_n].mean() - m[sel_p].mean() for m in M]); return dict(mean=float(a.mean()), sem=float(a.std(ddof=1) / np.sqrt(A)), n_pos=int((a > 0).sum()), p=float(signflip_pvalue(a, n_flips=100000, rng=7)[0]))
out["E1_asymmetry_face_leads"] = {n: dict(all_lags=asym(M), within_6=asym(M, 6)) for n, M in [("matched", Dm), ("mismatch", Dx), ("trial_specific", Dt)]}
DN = np.array([cor(r, "normal7") for r in R]); DS = np.array([cor(r, "strong7") for r in R]); dd = (DS - DN).mean(1)
out["H3_consistency"] = dict(n_actors_strong_lower=int((dd < 0).sum()), mean_diff_per_lag=float(dd.mean()),
                             pair_ratio_strong_over_normal_mean=float(np.mean([r["strong7"]["n_pairs0"] / r["normal7"]["n_pairs0"] for r in R])))
json.dump(out, open(os.path.join(d, "extra_checks.json"), "w"), indent=1); print(json.dumps(out, indent=1))
