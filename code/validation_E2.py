"""E2: false-positive-rate calibration on AUTOCORRELATED INDEPENDENT processes (true null).
Schemes compared (all use JIDT KSG k=4 for every MI value):
  naive   : frame-level permutation of V across the pooled sample  (the default permutation test; ignores autocorrelation)
  circ    : recording-level circular shift of V (ours, without Theiler window)
  circ+T  : recording-level circular shift + Theiler window W (ours, full)
usage: python validation_E2.py SEED N_REPS N_SURR OUTFILE
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import jidt_wrap as J, synth

seed, R, S, outf = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(seed)
MAXLAG = 12
rows = []
t0 = time.time()
for rep in range(R):
    A, V = synth.sim_shared_drive(n_rec=40, n=90, lead=0, null=True, rng=rng)   # V from an INDEPENDENT latent
    A = [a[:, :2] for a in A]; V = [v[:, :2] for v in V]                       # 2-D for speed
    W, _ = J.pick_theiler([[a[:, j] for a in A] for j in range(2)] + [[v[:, j] for v in V] for j in range(2)])
    n_list = [a.shape[0] for a in A]
    out = {"rep": rep, "W": W}
    # observed (without and with Theiler)
    obs_noT = J.mi(J.lagged_pairs(A, V, 0), k=4, theiler=0, seed=1)
    obs_T = J.mi(J.lagged_pairs(A, V, 0), k=4, theiler=W, seed=1)
    # naive frame permutation
    Vcat = np.concatenate(V, 0); cuts = np.cumsum(n_list)[:-1]
    s_naive = []
    for _ in range(S):
        perm = rng.permutation(len(Vcat)); Vp = np.split(Vcat[perm], cuts)
        s_naive.append(J.mi(J.lagged_pairs(A, Vp, 0), k=4, theiler=0, seed=1))
    s_circ, s_circT = [], []
    for _ in range(S):
        sh = J.draw_shifts(n_list, MAXLAG, W, rng)
        Vs = J.circ_shift(V, sh)
        s_circ.append(J.mi(J.lagged_pairs(A, Vs, 0), k=4, theiler=0, seed=1))
        s_circT.append(J.mi(J.lagged_pairs(A, Vs, 0), k=4, theiler=W, seed=1))
    p = lambda o, s: float((1 + (np.array(s) >= o).sum()) / (1 + len(s)))
    out.update(obs_noT=obs_noT, obs_T=obs_T, p_naive=p(obs_noT, s_naive), p_circ=p(obs_noT, s_circ), p_circT=p(obs_T, s_circT),
               sd_naive=float(np.std(s_naive, ddof=1)), sd_circ=float(np.std(s_circ, ddof=1)), sd_circT=float(np.std(s_circT, ddof=1)))
    rows.append(out)
    json.dump(rows, open(outf, "w"))
    if rep % 5 == 0:
        print(f"seed {seed} rep {rep+1}/{R}  [{time.time()-t0:.0f}s]", flush=True)
print("done", flush=True)
