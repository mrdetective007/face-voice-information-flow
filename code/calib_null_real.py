"""R0: FALSE-POSITIVE CALIBRATION ON REAL DATA MARGINALS.
Truth = NO audio-face coupling: audio of recording i is paired with the face of a random recording of a DIFFERENT actor,
and the face is circularly shifted by a random amount (> W+12 frames) so that no utterance template survives.
The full pipeline is then applied exactly as for the real analysis: aligned MI (lag 0) on the PCA states (KSG k=4, Theiler W),
per-actor surrogate correction D_a = MI - mean(MI_surrogates), actor-level sign-flip test. Repeat R times -> false-positive rate.
usage: python calib_null_real.py FEATURES SEED R S NACT OUT [NOISE]
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as PP, jidt_wrap as J, stats_utils as SU

feat, seed, R, S, nact, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
noise = float(sys.argv[7]) if len(sys.argv) > 7 else None
P = PP.prepare(feat)
actors = sorted({r["actor"] for r in P["recs"].values()})
series = [[r["A"][:, j] for r in P["recs"].values()] for j in range(P["pca_audio"]["d"])] + [[r["V"][:, j] for r in P["recs"].values()] for j in range(P["pca_face"]["d"])]
W, _ = J.pick_theiler(series)
rng = np.random.default_rng(seed)
allrecs = list(P["recs"].values()); rows = []; t0 = time.time()
for rep in range(R):
    acts = rng.choice(actors, nact, replace=False); Ds = []
    for a in acts:
        others = [r for r in allrecs if r["actor"] != a]
        A_l, V_l = [], []
        for r in PP.select(P, a, "all"):
            o = others[rng.integers(len(others))]
            L = min(len(r["A"]), len(o["V"])); m = W + 13
            sh = int(rng.integers(m, L - m + 1)) if L >= 2 * m else int(rng.integers(L // 3, L - L // 3 + 1))
            A_l.append(r["A"][:L]); V_l.append(np.roll(o["V"][:L], -sh, axis=0))
        nl = [len(x) for x in A_l]
        obs = J.mi(J.lagged_pairs(A_l, V_l, 0), k=4, theiler=W, seed=1, noise=noise)
        sur = [J.mi(J.lagged_pairs(A_l, J.circ_shift(V_l, J.draw_shifts(nl, 12, W, rng)), 0), k=4, theiler=W, seed=1, noise=noise) for _ in range(S)]
        Ds.append(obs - np.mean(sur))
    p, mean = SU.signflip_pvalue(np.array(Ds), n_flips=20000, rng=rng)
    rows.append(dict(rep=rep, W=W, p=p, meanD=mean, D=[float(x) for x in Ds])); json.dump(rows, open(outf, "w"))
    print(f"seed {seed} rep {rep+1}/{R} p={p:.3f} meanD={mean:+.4f} [{time.time()-t0:.0f}s]", flush=True)
print("done", flush=True)
