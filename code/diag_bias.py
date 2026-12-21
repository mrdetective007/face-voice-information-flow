"""Diagnose the positive null bias seen in R0. usage: python diag_bias.py FEATURES W ACTOR NDRAW S [NOISE]
Compares, on TRUE-NULL data (cross-actor pairing + random shift):
  o1   : MI of a null draw                                   (what the 'observed' value is under H0)
  o2   : MI of an INDEPENDENT second null draw               (should have the same mean as o1)
  sur  : mean MI over S own-recording circular-shift surrogates of the o1 data   (what we subtract)
  surU : same but shifts uniform over the FULL circle [1,L-1] (no margin)
If E[o1]==E[o2] but E[o1] > E[sur]  -> surrogate construction is the problem (not the estimator)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as PP, jidt_wrap as J
feat, W, actor, nd, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
noise = float(sys.argv[6]) if len(sys.argv) > 6 else None
P = PP.prepare(feat); allr = list(P["recs"].values()); rng = np.random.default_rng(7 + W)
mine = PP.select(P, actor, "all"); others = [r for r in allr if r["actor"] != actor]
def null_draw():
    A, V = [], []
    for r in mine:
        o = others[rng.integers(len(others))]; L = min(len(r["A"]), len(o["V"])); m = W + 13
        sh = int(rng.integers(m, L - m + 1)) if L >= 2 * m else int(rng.integers(L // 3, L - L // 3 + 1))
        A.append(r["A"][:L]); V.append(np.roll(o["V"][:L], -sh, axis=0))
    return A, V
mi = lambda A, V: J.mi(J.lagged_pairs(A, V, 0), k=4, theiler=W, seed=1, noise=noise)
R = []
for d in range(nd):
    A, V = null_draw(); nl = [len(x) for x in A]
    o1 = mi(A, V); A2, V2 = null_draw(); o2 = mi(A2, V2)
    sur = np.mean([mi(A, J.circ_shift(V, J.draw_shifts(nl, 12, W, rng))) for _ in range(S)])
    surU = np.mean([mi(A, J.circ_shift(V, [int(rng.integers(1, n)) for n in nl])) for _ in range(S)])
    R.append((o1, o2, sur, surU))
R = np.array(R); m = R.mean(0); se = R.std(0, ddof=1) / np.sqrt(nd)
print(f"W={W} actor={actor} draws={nd} S={S} noise={noise}")
for nme, a, b in zip(("o1 (null obs)", "o2 (indep null)", "sur (margin)", "surU (full circle)"), m, se): print(f"   {nme:18s} {a:+.4f} +- {b:.4f}")
print(f"   o1-sur = {m[0]-m[2]:+.4f} ; o1-o2 = {m[0]-m[1]:+.4f} ; o1-surU = {m[0]-m[3]:+.4f}")
