"""R5: power / minimum detectable effect (MDE) at the actual design (24 actors, actor-level random-effects sign-flip, alpha=.05 two-sided).
Uses the observed between-actor SD of the actor-level statistic from the real per-actor results; power by Monte-Carlo (normal actor effects, sign-flip test).
usage: python power_R5.py RESULTS_DIR OUT_JSON"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import group_stats as G
d, outp = sys.argv[1], sys.argv[2]
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "actor_*.pkl")))]; A = len(R); lags = np.arange(-12, 13)
cor = lambda r, c: G.corrected(r[c]["obs"], r[c]["sur"])
Dm = np.array([cor(r, "all") for r in R]); DN = np.array([cor(r, "normal7") for r in R]); DS = np.array([cor(r, "strong7") for r in R])
ip = int(np.where(lags == -3)[0][0]); rng = np.random.default_rng(0)
def power(delta, sd, n=A, nsim=2000, nflip=2000):
    hit = 0
    for _ in range(nsim):
        x = rng.normal(delta, sd, n); obs = abs(x.mean()); s = rng.choice([-1, 1], (nflip, n))
        hit += (1 + (np.abs((s * x).mean(1)) >= obs).sum()) / (1 + nflip) <= 0.05
    return hit / nsim
def mde(sd, target=.8):
    lo, hi = 0.0, 5 * sd
    for _ in range(14):
        mid = (lo + hi) / 2
        if power(mid, sd, nsim=400) >= target: hi = mid
        else: lo = mid
    return hi
out = {}
sd_peak = float(Dm[:, ip].std(ddof=1)); out["H2_peak_lag_-3"] = dict(observed=float(Dm[:, ip].mean()), sd_between_actors=sd_peak, MDE_80pct=float(mde(sd_peak)))
dd = (DS - DN).mean(1); sd_h3 = float(dd.std(ddof=1))
out["H3_mean_delta_over_lags"] = dict(observed=float(dd.mean()), sd_between_actors=sd_h3, MDE_80pct=float(mde(sd_h3)), power_at_observed=float(power(dd.mean(), sd_h3)))
out["H3_per_lag_-3"] = dict(observed=float((DS - DN)[:, ip].mean()), sd=float((DS - DN)[:, ip].std(ddof=1)), MDE_80pct=float(mde(float((DS - DN)[:, ip].std(ddof=1)))))
out["note"] = "Observed-SD plug-in; the MDE is the smallest true actor-mean effect detected with 80% power by the sign-flip test at n=24 (alpha .05, two-sided)."
json.dump(out, open(outp, "w"), indent=1); print(json.dumps(out, indent=1))
