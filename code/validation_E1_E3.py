"""E1: lag recovery (linear + nonlinear coupling), KSG vs Gaussian.  E3: TE direction/delay vs lagged MI.
Outputs: results/E1.json, results/E3.json
"""
import json, sys, time, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import jidt_wrap as J
import synth

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
LAGS = list(range(-12, 13))
LEAD = 4
rng = np.random.default_rng(2026)

# ------------------------------------------------------------------ E1
t0 = time.time()
E1 = {"lags": LAGS, "true_peak": -LEAD}
for coupling in ("linear", "quadratic"):
    A, V = synth.sim_shared_drive(n_rec=40, n=90, lead=LEAD, coupling=coupling, rng=rng)
    # Theiler window from the pinned rule (PREREG s4), computed on the A features only
    W, taus = J.pick_theiler([[a[:, j] for a in A] for j in range(A[0].shape[1])] +
                             [[v[:, j] for v in V] for j in range(V[0].shape[1])])
    ksg = J.lagged_mi_profile(A, V, LAGS, estimator="ksg", k=4, theiler=W, seed=1)
    gau = J.lagged_mi_profile(A, V, LAGS, estimator="gaussian")
    # surrogate null with common recording-level shifts across lags (S=30 for speed in this demo)
    S = 30
    sur = np.array([J.surrogate_profile(A, V, LAGS, J.draw_shifts([a.shape[0] for a in A], max(map(abs, LAGS)), W, rng),
                                        estimator="ksg", k=4, theiler=W, seed=1) for _ in range(S)])
    E1[coupling] = dict(theiler=W, tau_int=[float(t) for t in taus], ksg=ksg.tolist(), gauss=gau.tolist(),
                        surr_mean=sur.mean(0).tolist(), surr_p95=np.percentile(sur, 95, axis=0).tolist(),
                        surr_max_p95=float(np.percentile(sur.max(1), 95)),
                        peak_ksg=int(LAGS[int(np.argmax(ksg))]), peak_gauss=int(LAGS[int(np.argmax(gau))]))
    print(f"E1 {coupling:9s} W={W} peak KSG={E1[coupling]['peak_ksg']:+d}  Gauss={E1[coupling]['peak_gauss']:+d} "
          f"(true {-LEAD:+d})  KSG max={ksg.max():.3f}  FWER95 null-max={E1[coupling]['surr_max_p95']:.3f}  "
          f"Gauss max={gau.max():.3f}  [{time.time()-t0:.0f}s]", flush=True)
json.dump(E1, open(os.path.join(OUT, "E1.json"), "w"))

# ------------------------------------------------------------------ E3
t0 = time.time()
DELAY = 3
A, V = synth.sim_directed(n_rec=60, n=90, delay=DELAY, rng=rng)
us = list(range(1, 9))
te_av, te_va = [], []
for u in us:
    te_av.append(J.te_univariate(A, V, u=u, k=1, tau_e=1, knn=4)[0])
    te_va.append(J.te_univariate(V, A, u=u, k=2, tau_e=1, knn=4)[0])  # A is AR(2): k=2 fits dest history
mi_prof = J.lagged_mi_profile(A, V, list(range(-8, 9)), estimator="ksg", k=4, theiler=4, seed=1)
auto = {d: J.te_univariate(s, t, u=DELAY, auto_embed=True, kmax=3, taumax=2)[1:] for d, (s, t) in
        {"A->V": (A, V), "V->A": (V, A)}.items()}
E3 = dict(delay_true=DELAY, u=us, te_AtoV=te_av, te_VtoA=te_va, mi_lags=list(range(-8, 9)), mi=mi_prof.tolist(),
          ragwitz_k_tau=auto)
json.dump(E3, open(os.path.join(OUT, "E3.json"), "w"))
print("E3 TE A->V(u):", np.round(te_av, 3).tolist())
print("E3 TE V->A(u):", np.round(te_va, 3).tolist())
print("E3 lagged-MI  :", np.round(mi_prof, 3).tolist())
print("E3 Ragwitz (k,tau) dest history [kmax=3,taumax=2]:", auto, f"[{time.time()-t0:.0f}s]")
