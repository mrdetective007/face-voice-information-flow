"""E2b: NULL = recording-level state shared by both modalities (like emotion shifting loudness AND AU levels) but NO
within-recording temporal coupling. Pooled-frame MI is >0 by construction (between-recording covariation).
Question: which surrogate scheme answers the *temporal-coupling* question correctly?  Expected: circular shift (within recording,
preserves recording means) calibrated; naive frame permutation rejects ~always.
usage: python validation_E2b.py SEED N_REPS N_SURR OUT OFFSET_SD"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import jidt_wrap as J, synth
seed, R, S, outf, osd = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
rng = np.random.default_rng(seed); MAXLAG = 12; rows = []; t0 = time.time()
for rep in range(R):
    A, V = synth.sim_shared_drive(n_rec=40, n=90, lead=0, null=True, rng=rng)
    A = [a[:, :2] for a in A]; V = [v[:, :2] for v in V]
    m = rng.normal(0, osd, 40)                              # shared recording-level state
    A = [a + mi for a, mi in zip(A, m)]; V = [v + mi for v, mi in zip(V, m)]
    W, _ = J.pick_theiler([[a[:, j] for a in A] for j in range(2)] + [[v[:, j] for v in V] for j in range(2)])
    n_list = [a.shape[0] for a in A]
    obs = J.mi(J.lagged_pairs(A, V, 0), k=4, theiler=W, seed=1)
    Vcat = np.concatenate(V, 0); cuts = np.cumsum(n_list)[:-1]
    s_n = [J.mi(J.lagged_pairs(A, np.split(Vcat[rng.permutation(len(Vcat))], cuts), 0), k=4, theiler=W, seed=1) for _ in range(S)]
    s_c = [J.mi(J.lagged_pairs(A, J.circ_shift(V, J.draw_shifts(n_list, MAXLAG, W, rng)), 0), k=4, theiler=W, seed=1) for _ in range(S)]
    p = lambda o, s: float((1 + (np.array(s) >= o).sum()) / (1 + len(s)))
    rows.append(dict(rep=rep, obs=obs, p_naive=p(obs, s_n), p_circT=p(obs, s_c), mean_naive=float(np.mean(s_n)), mean_circ=float(np.mean(s_c))))
    json.dump(rows, open(outf, "w"))
    if rep % 5 == 0: print(f"seed {seed} rep {rep+1}/{R} [{time.time()-t0:.0f}s]", flush=True)
print("done", flush=True)
