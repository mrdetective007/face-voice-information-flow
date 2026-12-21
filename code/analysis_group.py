"""Group-level inference from cached per-actor results -> <dir>/group.json.
Implements PREREG s5 (H1-H3, Holm over the 3 confirmatory omnibus tests, BH within families) + v1.3 R1 (mismatch control),
R2 (split-half / sex), R3 (sensitivity peaks).  Actor = unit of replication."""
import glob, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import group_stats as G
from stats_utils import signflip_pvalue, bh_fdr, cluster_bootstrap_peak
from features import AU_COLS, AUDIO_COLS


def load(d):
    cal = json.load(open(os.path.join(d, "calibration.json")))
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "actor_*.pkl")))]
    return cal, R


def prof(R, cond):
    """per-actor corrected profiles D (A, L) for a condition"""
    return np.array([G.corrected(r[cond]["obs"], r[cond]["sur"]) for r in R])


def main(d):
    cal, R = load(d); lags = np.array(cal["lags"]); A_ = len(R)
    actors = np.array([r["actor"] for r in R])
    print(f"{A_} actors, W={cal['theiler_W']}")
    st = lambda c, k: np.array([r[c][k] for r in R]); sur = lambda c: [r[c]["sur"] for r in R]
    h2 = G.h2(st("all", "obs"), sur("all"), lags)
    h3 = G.h3(st("normal7", "obs"), sur("normal7"), st("strong7", "obs"), sur("strong7"), lags)
    pairs = [f"{a}|{b}" for a in AUDIO_COLS for b in AU_COLS]
    h1 = G.h1(np.array([r["rq1_D"].ravel() for r in R]), pairs)
    conf = G.confirmatory(h1["p_omnibus"], h2["p_T2"], h3["p_T3"])
    gauss_peak = int(lags[int(np.argmax(np.mean([r["all"]["gauss"] for r in R], 0)))])
    out = dict(n_actors=A_, calibration=cal, confirmatory_holm=conf)
    out["H1"] = dict(p_omnibus=h1["p_omnibus"], n_reject_BH=int(np.sum(h1["reject"])),
                     table=[dict(pair=n, meanD=float(m), p=float(p), p_bh=float(q)) for n, m, p, q in zip(pairs, h1["mean_D"], h1["p"], h1["p_bh"])])
    out["H2"] = dict(T2=h2["T2"], p=h2["p_T2"], peak_lag=h2["peak_lag"], peak_ci=h2["peak_ci"], gaussian_peak_lag=gauss_peak,
                     lags=lags.tolist(), D_mean=h2["D_mean"].tolist(), D_sem=h2["D_sem"].tolist(), p_lag=h2["p_lag"].tolist(), p_lag_bh=h2["p_lag_bh"].tolist())
    # ---- pessimistic-bias sensitivity (R0): subtract the LARGEST null bias seen (+0.0063 nats) from every per-lag D and re-test ----
    BIAS = 0.0063
    Dall = prof(R, "all") - BIAS
    pb = np.array([signflip_pvalue(Dall[:, j], n_flips=100000, rng=500 + j)[0] for j in range(len(lags))]); _, pbb = bh_fdr(pb, 0.05)
    out["H2_bias_sensitivity"] = dict(bias_subtracted=BIAS, n_lags_sig_BH_before=int(np.sum(np.array(h2["p_lag_bh"]) <= 0.05)),
                                      n_lags_sig_BH_after=int(np.sum(pbb <= 0.05)), p_lag_bh_after=pbb.tolist(),
                                      sig_lags_after=[int(l) for l in lags[pbb <= 0.05]])
    out["H3"] = dict(T3=h3["T3"], p=h3["p_T3"], amp_diff=h3["amp_mean"], p_amp=h3["p_amp"], centroid_diff=h3["centroid_diff_mean"], p_timing=h3["p_timing"],
                     peakN=h3["peakN"], ciN=h3["ciN"], peakS=h3["peakS"], ciS=h3["ciS"], DN=h3["DN_mean"].tolist(), DS=h3["DS_mean"].tolist(),
                     Delta=h3["Delta_mean"].tolist(), Delta_sem=h3["Delta_sem"].tolist(), p_lag_bh=list(map(float, h3["p_lag_bh"])),
                     n_pairs_normal=float(np.mean([r["normal7"]["n_pairs0"] for r in R])), n_pairs_strong=float(np.mean([r["strong7"]["n_pairs0"] for r in R])))
    # ---- R1 mismatch control: trial-specific coupling = D_matched - D_mismatched ----------------------------------
    if "mm" in R[0]:
        Dm, Dx = prof(R, "all"), prof(R, "mm"); Delta = Dm - Dx
        p = np.array([signflip_pvalue(Delta[:, j], n_flips=100000, rng=j, alternative="greater")[0] for j in range(len(lags))])
        _, pbh = bh_fdr(p, 0.05)
        pk, ci, _ = cluster_bootstrap_peak(Delta, lags, rng=3)
        pkx, cix, _ = cluster_bootstrap_peak(Dx, lags, rng=4)
        out["R1"] = dict(D_matched=Dm.mean(0).tolist(), D_mismatch=Dx.mean(0).tolist(), D_mismatch_sem=(Dx.std(0, ddof=1) / np.sqrt(A_)).tolist(),
                         D_trial=Delta.mean(0).tolist(), D_trial_sem=(Delta.std(0, ddof=1) / np.sqrt(A_)).tolist(), p_lag=p.tolist(), p_lag_bh=pbh.tolist(),
                         peak_trial=float(pk), peak_trial_ci=[float(ci[0]), float(ci[1])], peak_mismatch=float(pkx), peak_mismatch_ci=[float(cix[0]), float(cix[1])],
                         template_fraction_at_peak=float(Dx.mean(0)[np.argmax(Dm.mean(0))] / Dm.mean(0).max()),
                         n_pairs_mm=float(np.mean([r["mm"]["n_pairs0"] for r in R])))
    # ---- R2 split-half (odd/even actors) + sex -------------------------------------------------------------------
    D = prof(R, "all"); odd = actors % 2 == 1
    if odd.sum() >= 3 and (~odd).sum() >= 3:
        m1, m2 = D[odd].mean(0), D[~odd].mean(0)
        out["R2"] = dict(n_odd=int(odd.sum()), n_even=int((~odd).sum()), peak_odd=int(lags[np.argmax(m1)]), peak_even=int(lags[np.argmax(m2)]),
                         profile_corr=float(np.corrcoef(m1, m2)[0, 1]), D_odd=m1.tolist(), D_even=m2.tolist(),
                         note="RAVDESS odd actor ids = male, even = female; a split-half by id is also a sex split")
    # ---- R3 sensitivity (observed profiles, peak lag & correlation with primary) ---------------------------------
    if "sens" in R[0]:
        base = np.mean([r["all"]["obs"] for r in R], 0); sens = {}
        for k in R[0]["sens"]:
            m = np.mean([r["sens"][k] for r in R], 0); sens[k] = dict(peak=int(lags[np.argmax(m)]), corr_with_primary=float(np.corrcoef(base, m)[0, 1]), max=float(m.max()))
        sens["gaussian"] = dict(peak=gauss_peak, corr_with_primary=float(np.corrcoef(base, np.mean([r["all"]["gauss"] for r in R], 0))[0, 1]))
        sens["primary_obs"] = dict(peak=int(lags[np.argmax(base)]), max=float(base.max()))
        out["R3"] = sens
    out["n_pairs_all"] = float(np.mean([r["all"]["n_pairs0"] for r in R]))
    json.dump(out, open(os.path.join(d, "group.json"), "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in out if k in ("confirmatory_holm",)}, indent=1, default=float))
    for k in ("H2", "H2_bias_sensitivity", "H3", "R1", "R2", "R3"):
        if k in out:
            v = {a: b for a, b in out[k].items() if not isinstance(b, list)}
            print(k, json.dumps(v, default=float)[:900])


if __name__ == "__main__":
    main(sys.argv[1])
