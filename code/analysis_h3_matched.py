"""R8 (PREREG v1.5, post-hoc robustness): H3 with the strong-intensity data SUBSAMPLED so that it has no more frames than the
normal-intensity data (strong clips are ~10% longer => more pairs; KSG bias and variance depend on n).
Per actor: B random subsets of strong7 recordings (total frames <= normal7 total frames), full surrogate correction (S_sub), D_strong
averaged over the B draws (the correction is linear, so averaging obs and surrogate profiles is exact). D_normal is re-used from the main run.
usage: python analysis_h3_matched.py --features F --main results\real --procs 6 [--B 3 --S 40]
"""
import argparse, glob, json, os, pickle, sys, time
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LAGS = list(range(-12, 13)); MAXLAG = 12; K = 4


def _init():
    import jidt_wrap  # noqa: F401


def subsample(recs, cap, rng):
    order = rng.permutation(len(recs)); keep, tot = [], 0
    for i in order:
        n = len(recs[i]["A"])
        if tot + n <= cap:
            keep.append(recs[i]); tot += n
    return keep, tot


def job(arg):
    import jidt_wrap as J
    actor, normal, strong, W, B, S, seed = arg
    rng = np.random.default_rng(seed + 7000 + actor)
    cap = sum(len(r["A"]) for r in normal)
    obs, sur, tots = [], [], []
    t0 = time.time()
    for b in range(B):
        sub, tot = subsample(strong, cap, rng)
        A = [r["A"] for r in sub]; V = [r["V"] for r in sub]; nl = [a.shape[0] for a in A]
        obs.append(J.lagged_mi_profile(A, V, LAGS, estimator="ksg", k=K, theiler=W, seed=seed))
        sur.append(np.array([J.surrogate_profile(A, V, LAGS, J.draw_shifts(nl, MAXLAG, W, rng), estimator="ksg", k=K, theiler=W, seed=seed) for _ in range(S)]))
        tots.append((len(sub), tot))
    return dict(actor=actor, obs=np.mean(obs, 0), sur=np.mean(sur, 0), frames_normal=cap, draws=tots, secs=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--main", required=True)
    ap.add_argument("--B", type=int, default=3); ap.add_argument("--S", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--actors", type=int, nargs="*"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import preprocess as PP
    cal = json.load(open(os.path.join(a.main, "calibration.json"))); W = cal["theiler_W"]
    P = PP.prepare(a.features)
    actors = sorted({r["actor"] for r in P["recs"].values()})
    if a.actors: actors = [x for x in actors if x in a.actors]
    jobs = []
    for act in actors:
        f = os.path.join(a.main, f"h3m_actor_{act:02d}.pkl")
        if not os.path.exists(f):
            jobs.append((act, PP.select(P, act, "normal7"), PP.select(P, act, "strong7"), W, a.B, a.S, a.seed))
    print(f"{len(jobs)} jobs", flush=True)
    with mp.get_context("spawn").Pool(a.procs, initializer=_init) as pool:
        for res in pool.imap_unordered(job, jobs):
            pickle.dump(res, open(os.path.join(a.main, f"h3m_actor_{res['actor']:02d}.pkl"), "wb")); print(f"  actor {res['actor']:02d} {res['secs']:.0f}s", flush=True)
    # ---- group test (same statistics as H3) ----
    import group_stats as G
    from stats_utils import signflip_pvalue
    M = {r: pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(a.main, "h3m_actor_*.pkl"))) for r in [int(os.path.basename(f)[10:12])]}
    Rm = {int(os.path.basename(f)[6:8]): pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(a.main, "actor_*.pkl"))}
    acts = sorted(M)
    obsN = np.array([Rm[x]["normal7"]["obs"] for x in acts]); surN = [Rm[x]["normal7"]["sur"] for x in acts]
    obsS = np.array([M[x]["obs"] for x in acts]); surS = [M[x]["sur"] for x in acts]
    h = G.h3(obsN, surN, obsS, surS, np.array(LAGS))
    out = dict(n_actors=len(acts), T3=h["T3"], p=h["p_T3"], amp_sum_diff=h["amp_mean"], p_amp=h["p_amp"], p_timing=h["p_timing"],
               Delta=h["Delta_mean"].tolist(), Delta_sem=h["Delta_sem"].tolist(), p_lag_bh=list(map(float, h["p_lag_bh"])),
               frames_normal_mean=float(np.mean([M[x]["frames_normal"] for x in acts])),
               frames_strong_subsample_mean=float(np.mean([np.mean([d[1] for d in M[x]["draws"]]) for x in acts])))
    json.dump(out, open(os.path.join(a.main, "h3_matched.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1, default=float))


if __name__ == "__main__":
    main()
