"""E3 diagnostics: is TE(V->A)>0 in the directed simulation estimator bias? + E3b: common drive (no causal arrow)."""
import json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import jidt_wrap as J, synth
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(7)
DELAY = 3
us = list(range(1, 9))
res = {}
t0 = time.time()
A, V = synth.sim_directed(n_rec=60, n=90, delay=DELAY, rng=rng)
def prof(S, T, est, knn=4, kh=2):
    return [J.te_univariate(S, T, u=u, k=kh, tau_e=1, estimator=est, knn=knn)[0] for u in us]
res["directed"] = {
 "gauss_AtoV": prof(A, V, "gauss", kh=1), "gauss_VtoA": prof(V, A, "gauss", kh=2),
 "ksg4_VtoA_k2": prof(V, A, "ksg", 4, 2), "ksg8_VtoA_k2": prof(V, A, "ksg", 8, 2),
 "ksg4_VtoA_k3": prof(V, A, "ksg", 4, 3), "ksg4_AtoV_k1": prof(A, V, "ksg", 4, 1)}
# circular-shift surrogate for TE V->A at u=2 (source shifted within recording, shift in [10, n-10])
def te_surr(S, T, u, kh, n_s=40):
    vals = []
    for _ in range(n_s):
        sh = [int(rng.integers(10, s.shape[0] - 9)) for s in S]
        Ss = [np.roll(s, -k, axis=0) for s, k in zip(S, sh)]
        vals.append(J.te_univariate(Ss, T, u=u, k=kh, tau_e=1, knn=4)[0])
    return np.array(vals)
for name, (S, T, kh) in {"AtoV": (A, V, 1), "VtoA": (V, A, 2)}.items():
    for u in (2, 3):
        obs = J.te_univariate(S, T, u=u, k=kh, tau_e=1, knn=4)[0]
        su = te_surr(S, T, u, kh)
        res["directed"][f"surr_{name}_u{u}"] = dict(obs=obs, surr_mean=float(su.mean()), surr_sd=float(su.std(ddof=1)),
                                                    p=float((1 + (su >= obs).sum()) / (1 + su.size)))
# ---- E3b common drive, no causal arrow: V = g(x_{t+4}) leads A = f(x_t)
A2, V2 = synth.sim_shared_drive(n_rec=60, n=90, lead=4, coupling="linear", rng=rng)
a1 = [a[:, :1] for a in A2]; v1 = [v[:, :1] for v in V2]
res["common_drive"] = {"te_AtoV": [J.te_univariate(a1, v1, u=u, k=2, tau_e=1, knn=4)[0] for u in us],
                       "te_VtoA": [J.te_univariate(v1, a1, u=u, k=2, tau_e=1, knn=4)[0] for u in us],
                       "gauss_AtoV": [J.te_univariate(a1, v1, u=u, k=2, tau_e=1, estimator="gauss")[0] for u in us],
                       "gauss_VtoA": [J.te_univariate(v1, a1, u=u, k=2, tau_e=1, estimator="gauss")[0] for u in us]}
json.dump(res, open(os.path.join(OUT, "E3_diag.json"), "w"))
r = res["directed"]
f = lambda x: np.round(x, 3).tolist()
print("DIRECTED (truth: A->V peaks u=3; V->A = 0)")
for k in ("gauss_AtoV", "gauss_VtoA", "ksg4_AtoV_k1", "ksg4_VtoA_k2", "ksg8_VtoA_k2", "ksg4_VtoA_k3"):
    print(f"  {k:14s}", f(r[k]))
for k in [k for k in r if k.startswith("surr_")]:
    print(" ", k, {a: round(b, 4) for a, b in r[k].items()})
c = res["common_drive"]
print("COMMON DRIVE (no causal arrow; V reflects x 4 frames ahead of A)")
for k in c: print(f"  {k:12s}", f(c[k]))
print(f"[{time.time()-t0:.0f}s]")
