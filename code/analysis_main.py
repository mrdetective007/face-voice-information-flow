"""Main analysis driver (RQ1-RQ3).  Every information-theoretic number is computed by JIDT (jidt_wrap.py).

python analysis_main.py --features data/ravdess_features.csv.gz --out results/real --S 49 --procs 2
Stages are cached (npz/json) so a crash/restart resumes.  See PREREG.md for every rule.
"""
import argparse, json, os, sys, time, pickle
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LAGS = list(range(-12, 13))
MAXLAG = 12
K = 4
CONDS = ["all", "normal7", "strong7"]


def _init():
    import jidt_wrap  # noqa: F401  (starts the JVM in each spawned worker)


def actor_job(arg):
    """All surrogate-corrected quantities for ONE actor (the unit of replication)."""
    import jidt_wrap as J
    from features import AU_COLS, AUDIO_COLS
    actor, recs_by_cond, W, S_all, S_sub, seed = arg
    rng = np.random.default_rng(seed + actor)
    out = {"actor": actor}
    t0 = time.time()
    # ---- lag profiles on the PCA states (H2, H3, R1) ------------------------------------------------------------
    for cond, recs in recs_by_cond.items():
        S = S_all if cond == "all" else S_sub
        A = [r["A"] for r in recs]; V = [r["V"] for r in recs]
        n_list = [a.shape[0] for a in A]
        obs = J.lagged_mi_profile(A, V, LAGS, estimator="ksg", k=K, theiler=W, seed=seed)
        gau = J.lagged_mi_profile(A, V, LAGS, estimator="gaussian")
        sur = np.array([J.surrogate_profile(A, V, LAGS, J.draw_shifts(n_list, MAXLAG, W, rng),
                                            estimator="ksg", k=K, theiler=W, seed=seed) for _ in range(S)])
        out[cond] = dict(obs=obs, gauss=gau, sur=sur, n_pairs0=int(sum(len(a) for a, _ in J.lagged_pairs(A, V, 0))), n_rec=len(recs))
        if cond == "all":     # R3 sensitivity: observed profile only (no surrogates), reported never selected
            A_, V_ = A, V
            out["sens"] = dict(k3=J.lagged_mi_profile(A_, V_, LAGS, estimator="ksg", k=3, theiler=W, seed=seed),
                               k8=J.lagged_mi_profile(A_, V_, LAGS, estimator="ksg", k=8, theiler=W, seed=seed),
                               W2=J.lagged_mi_profile(A_, V_, LAGS, estimator="ksg", k=K, theiler=min(2 * W, 30), seed=seed),
                               noise1e3=J.lagged_mi_profile(A_, V_, LAGS, estimator="ksg", k=K, theiler=W, seed=seed, noise=1e-3))
    # ---- RQ1: aligned (lag 0) scalar pairs, 5 audio x 5 AU, KSG + surrogates ---------------------------------------
    recs = recs_by_cond["all"]
    n_list = [r["scalars_A"].shape[0] for r in recs]
    sh = [J.draw_shifts(n_list, MAXLAG, W, rng) for _ in range(S_sub)]
    D, Dg = np.zeros((len(AUDIO_COLS), len(AU_COLS))), np.zeros((len(AUDIO_COLS), len(AU_COLS)))
    for i in range(len(AUDIO_COLS)):
        for j in range(len(AU_COLS)):
            A = [r["scalars_A"][:, [i]] for r in recs]; V = [r["scalars_V"][:, [j]] for r in recs]
            o = J.mi(J.lagged_pairs(A, V, 0), k=K, theiler=W, seed=seed)
            s = [J.mi(J.lagged_pairs(A, J.circ_shift(V, s_), 0), k=K, theiler=W, seed=seed) for s_ in sh]
            D[i, j] = o - np.mean(s)
            Dg[i, j] = J.mi(J.lagged_pairs(A, V, 0), estimator="gaussian")
    out["rq1_D"], out["rq1_gauss"] = D, Dg
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--S", type=int, default=99, help="surrogates for the main (all-recordings) lag profile; H2 omnibus null needs many");
    ap.add_argument("--S_sub", type=int, default=40, help="surrogates for normal7/strong7/mismatch/RQ1 (only the surrogate MEAN is used there)"); ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--actors", type=int, nargs="*", default=None); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import preprocess as PP, jidt_wrap as J
    P = PP.prepare(a.features)
    actors = sorted({r["actor"] for r in P["recs"].values()})
    if a.actors:
        actors = [x for x in actors if x in a.actors]
    # ---- calibration pass (no cross-modal statistic): tau_int, Theiler W, ESS -------------------------------
    series = [[r["A"][:, j] for r in P["recs"].values()] for j in range(P["pca_audio"]["d"])] + \
             [[r["V"][:, j] for r in P["recs"].values()] for j in range(P["pca_face"]["d"])]
    W, taus = J.pick_theiler(series)
    nfr = sum(len(r["A"]) for r in P["recs"].values())
    calib = dict(theiler_W=W, tau_int=[float(t) for t in taus], n_frames=int(nfr), n_recordings=len(P["recs"]),
                 ess_total=[float(nfr / t) for t in taus], d_audio=P["pca_audio"]["d"], d_face=P["pca_face"]["d"],
                 var_audio=[float(x) for x in P["pca_audio"]["ratio"]], var_face=[float(x) for x in P["pca_face"]["ratio"]],
                 loadings_audio=P["pca_audio"]["comps"].tolist(), loadings_face=P["pca_face"]["comps"].tolist(),
                 lags=LAGS, k=K, S=a.S, S_sub=a.S_sub, silence_db=PP.SILENCE_DB)
    json.dump(calib, open(os.path.join(a.out, "calibration.json"), "w"), indent=1)
    print(f"calibration: W={W} tau_int={np.round(taus,2).tolist()} d_audio={calib['d_audio']} d_face={calib['d_face']}", flush=True)
    # ---- per-actor jobs --------------------------------------------------------------------------------------
    jobs = []
    for act in actors:
        f = os.path.join(a.out, f"actor_{act:02d}.pkl")
        if os.path.exists(f):
            continue
        rbc = {c: PP.select(P, act, c) for c in CONDS}
        rbc["mm"] = PP.build_mismatch(rbc["all"], np.random.default_rng(a.seed * 1000 + act))
        jobs.append((act, rbc, W, a.S, a.S_sub, a.seed))
    print(f"{len(jobs)} actor jobs to run ({len(actors)-len(jobs)} cached)", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.procs, initializer=_init) as pool:
        for res in pool.imap_unordered(actor_job, jobs):
            pickle.dump(res, open(os.path.join(a.out, f"actor_{res['actor']:02d}.pkl"), "wb"))
            print(f"  actor {res['actor']:02d} done in {res['secs']:.0f}s  [{time.time()-t0:.0f}s total]", flush=True)


if __name__ == "__main__":
    main()
