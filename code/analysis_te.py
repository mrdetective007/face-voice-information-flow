"""Delay-resolved transfer entropy between audio PC1 and face PC1 (PREREG s5.5), every number from JIDT (jidt_wrap.te_univariate).
Per actor and direction (V->A, A->V): (1) history length k and embedding delay tau_e from JIDT's Ragwitz criterion (destination history only),
chosen ONCE on all of the actor's valid runs at delay u=1, then frozen for all delays and surrogates; (2) KSG TE at source delays u=1..12;
(3) S circular-shift surrogates of the SOURCE within each run (common shifts across delays); (4) observed-only profiles for knn in {3,5,8}
(gate c) and for the Gaussian (linear) TE estimator.  Runs = maximal NaN-free stretches >= MIN_RUN frames (one JIDT observation set each, so
histories never straddle a gap or a recording).
usage: python analysis_te.py --features F --out results\\te --S 30 --procs 4 [--fixed K TAU]   (--fixed: identical history (K, TAU) in BOTH directions, no auto-embedding; R9)
"""
import argparse, json, os, pickle, sys, time
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DELAYS = list(range(1, 13)); MIN_RUN = 20; MAXSHIFT = 12


def _init():
    import jidt_wrap  # noqa: F401


def runs_of(rec, ia=0, iv=0):
    a, v = rec["A"][:, ia], rec["V"][:, iv]
    ok = ~(np.isnan(a) | np.isnan(v)); idx = np.flatnonzero(ok); out = []
    if idx.size:
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if r.size >= MIN_RUN:
                out.append((a[r].copy(), v[r].copy()))
    return out


def job(arg):
    import jidt_wrap as J
    actor, runs, S, seed, fixed = arg
    rng = np.random.default_rng(seed + 31 * actor); t0 = time.time()
    A = [r[0] for r in runs]; V = [r[1] for r in runs]; nl = [len(a) for a in A]
    out = dict(actor=actor, n_runs=len(runs), n_frames=int(sum(nl)), delays=DELAYS, S=S)
    for name, X, Y in (("VtoA", V, A), ("AtoV", A, V)):
        kh, te = fixed if fixed else J.te_univariate(X, Y, u=1, auto_embed=True, kmax=5, taumax=4, seed=seed)[1:]
        d = dict(k=kh, tau_e=te)
        d["obs"] = np.array([J.te_univariate(X, Y, u=u, k=kh, tau_e=te, knn=4, seed=seed)[0] for u in DELAYS])
        d["gauss"] = np.array([J.te_univariate(X, Y, u=u, k=kh, tau_e=te, estimator="gaussian")[0] for u in DELAYS])
        for kn in (3, 5, 8):
            d[f"knn{kn}"] = np.array([J.te_univariate(X, Y, u=u, k=kh, tau_e=te, knn=kn, seed=seed)[0] for u in DELAYS])
        sur = []
        for _ in range(S):
            Xs = J.circ_shift(X, J.draw_shifts(nl, MAXSHIFT, 0, rng))
            sur.append([J.te_univariate(Xs, Y, u=u, k=kh, tau_e=te, knn=4, seed=seed)[0] for u in DELAYS])
        d["sur"] = np.array(sur); out[name] = d
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--S", type=int, default=30); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--actors", type=int, nargs="*"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--fixed", type=int, nargs=2, default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import preprocess as PP
    P = PP.prepare(a.features)
    actors = sorted({r["actor"] for r in P["recs"].values()})
    if a.actors: actors = [x for x in actors if x in a.actors]
    jobs = []
    for act in actors:
        if os.path.exists(os.path.join(a.out, f"te_actor_{act:02d}.pkl")): continue
        runs = [rr for r in P["recs"].values() if r["actor"] == act for rr in runs_of(r)]
        jobs.append((act, runs, a.S, a.seed, tuple(a.fixed) if a.fixed else None))
    print(f"{len(jobs)} TE jobs", flush=True); t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        for res in pool.imap_unordered(job, jobs):
            pickle.dump(res, open(os.path.join(a.out, f"te_actor_{res['actor']:02d}.pkl"), "wb"))
            print(f"  actor {res['actor']:02d} {res['secs']:.0f}s  k_VtoA={res['VtoA']['k']} tau={res['VtoA']['tau_e']} | k_AtoV={res['AtoV']['k']} tau={res['AtoV']['tau_e']}  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
