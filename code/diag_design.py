"""Is the R0 bias caused by the NULL GENERATOR (non-exchangeable obs vs surrogate shifts) or by the estimator?
Designs (true null: cross-actor random partner recording; scalar PCs A2=loudness-like, V3=mouth-opening-like; or full 3D with --full):
  D0 : obs shift restricted to [W+13, L-W-13] (R0 design); surrogate shifts = pipeline's draw_shifts           (what R0 did)
  D1 : obs shift UNIFORM on the full circle [1, L-1]; surrogate shifts UNIFORM on the full circle             (exchangeable by construction)
  D2 : obs shift full circle; surrogate shifts = pipeline's draw_shifts (margin)                              (pipeline surrogates vs unbiased null)
Reports mean D = MI_obs - mean(MI_sur) over actors x draws with SE (cluster = actor).
usage: python diag_design.py FEATURES W NDRAW S PROC_INDEX N_PROCS [full]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as PP, jidt_wrap as J
feat, W, nd, S, pi, npr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
full = len(sys.argv) > 7
P = PP.prepare(feat); allr = list(P["recs"].values()); actors = sorted({r["actor"] for r in allr})[pi::npr]
rng = np.random.default_rng(1000 + pi)
sel = (lambda M: M) if full else (lambda M: M)
out = {k: [] for k in ("D0", "D1", "D2")}
for a in actors:
    mine = PP.select(P, a, "all"); others = [r for r in allr if r["actor"] != a]
    for _ in range(nd):
        parts = [(r, others[rng.integers(len(others))]) for r in mine]
        def build(shiftfun):
            A, V = [], []
            for r, o in parts:
                L = min(len(r["A"]), len(o["V"])); a_, v_ = r["A"][:L], o["V"][:L]
                if not full: a_, v_ = a_[:, [1]], v_[:, [2]]            # PC2 (loudness) x PC3 (mouth opening)
                A.append(a_); V.append(np.roll(v_, -shiftfun(L), axis=0))
            return A, V
        restricted = lambda L: int(rng.integers(W + 13, L - W - 13 + 1)) if L >= 2 * (W + 13) else int(rng.integers(L // 3, L - L // 3 + 1))
        circle = lambda L: int(rng.integers(1, L))
        mi = lambda A, V: J.mi(J.lagged_pairs(A, V, 0), k=4, theiler=W, seed=1)
        for name, shf, sfun in (("D0", restricted, "margin"), ("D1", circle, "circle"), ("D2", circle, "margin")):
            A, V = build(shf); nl = [len(x) for x in A]
            o = mi(A, V)
            sh = (lambda: J.draw_shifts(nl, 12, W, rng)) if sfun == "margin" else (lambda: [int(rng.integers(1, n)) for n in nl])
            s = np.mean([mi(A, J.circ_shift(V, sh())) for _ in range(S)])
            out[name].append((a, o - s))
import json; json.dump({k: [(int(a), float(d)) for a, d in v] for k, v in out.items()}, open(f"results/R0/design_{pi}.json", "w"))
print("done", flush=True)
