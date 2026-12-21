"""Group-level inference implementing PREREG s5 (actor = unit of replication).

Per actor a and condition: obs[a] (n_lags,) = JIDT KSG MI profile; sur[a] (S, n_lags) = surrogate profiles
(common recording-level shifts across lags).  D_a = obs - mean(sur).
"""
import numpy as np
from stats_utils import signflip_pvalue, bh_fdr, holm, cluster_bootstrap_peak


def corrected(obs, sur):
    return np.asarray(obs, float) - np.asarray(sur, float).mean(0)


def peak_stat(D):
    """T = max_tau D - median_tau D  (H2 'peakedness' statistic)."""
    return np.max(D, axis=-1) - np.median(D, axis=-1)


def centroid_lag(D, lags):
    Dp = np.clip(D, 0, None)
    s = Dp.sum(-1)
    return np.where(s > 0, (Dp * np.asarray(lags)).sum(-1) / np.where(s > 0, s, 1), np.nan)


def h2(obs, sur, lags, n_null=100_000, rng=0):
    """obs: (A, L); sur: list of (S, L) per actor.  Returns dict with per-lag + omnibus + peak CI."""
    rng = np.random.default_rng(rng)
    A_, L = obs.shape
    D = np.array([corrected(obs[a], sur[a]) for a in range(A_)])
    # per-lag random-effects sign-flip, BH across lags
    pl = np.array([signflip_pvalue(D[:, j], n_flips=n_null, rng=rng)[0] for j in range(L)])
    rej, padj = bh_fdr(pl, 0.05)
    # omnibus T2: group mean of per-actor peakedness vs null built from per-actor surrogate profiles
    T_obs = float(peak_stat(D).mean())
    Tsur = [peak_stat(s - s.mean(0)) for s in sur]                       # per actor, S values
    null = np.mean([rng.choice(t, size=n_null) for t in Tsur], axis=0)    # independent draw per actor
    p2 = float((1 + (null >= T_obs).sum()) / (1 + n_null))
    peak, ci, _ = cluster_bootstrap_peak(D, lags, rng=rng)
    return dict(D_mean=D.mean(0), D_sem=D.std(0, ddof=1) / np.sqrt(A_), p_lag=pl, p_lag_bh=padj, reject_lag=rej,
                T2=T_obs, p_T2=p2, peak_lag=float(peak), peak_ci=[float(ci[0]), float(ci[1])], D=D)


def h3(obsN, surN, obsS, surS, lags, n_flips=100_000, rng=0):
    """Actor-level condition swap (PREREG v1.2): Delta_a = D_a^strong - D_a^normal; sign-flip whole vectors."""
    rng = np.random.default_rng(rng)
    A_, L = obsN.shape
    DN = np.array([corrected(obsN[a], surN[a]) for a in range(A_)])
    DS = np.array([corrected(obsS[a], surS[a]) for a in range(A_)])
    Delta = DS - DN
    T3 = float(np.abs(Delta.mean(0)).mean())
    signs = rng.choice([-1.0, 1.0], size=(n_flips, A_))
    null = np.abs((signs[:, :, None] * Delta[None]).mean(1)).mean(1)
    p3 = float((1 + (null >= T3).sum()) / (1 + n_flips))
    pl = np.array([signflip_pvalue(Delta[:, j], n_flips=n_flips, rng=rng, alternative="two-sided")[0] for j in range(L)])
    _, pl_bh = bh_fdr(pl, 0.05)
    amp = DS.sum(1) - DN.sum(1)
    cN, cS = centroid_lag(DN, lags), centroid_lag(DS, lags)
    tim = cS - cN
    ok = ~np.isnan(tim)
    p_amp = signflip_pvalue(amp, n_flips=n_flips, rng=rng, alternative="two-sided")[0]
    p_tim = signflip_pvalue(tim[ok], n_flips=n_flips, rng=rng, alternative="two-sided")[0] if ok.sum() > 3 else np.nan
    pkN, ciN, _ = cluster_bootstrap_peak(DN, lags, rng=rng)
    pkS, ciS, _ = cluster_bootstrap_peak(DS, lags, rng=rng)
    return dict(Delta_mean=Delta.mean(0), Delta_sem=Delta.std(0, ddof=1) / np.sqrt(A_), T3=T3, p_T3=p3, p_lag=pl, p_lag_bh=pl_bh,
                amp_mean=float(amp.mean()), p_amp=float(p_amp), centroid_diff_mean=float(np.nanmean(tim)), p_timing=float(p_tim),
                DN_mean=DN.mean(0), DS_mean=DS.mean(0), peakN=float(pkN), ciN=ciN.tolist(), peakS=float(pkS), ciS=ciS.tolist())


def h1(Dpairs, names, n_flips=100_000, rng=0):
    """Dpairs: (A, P) surrogate-corrected aligned MI per actor and scalar pair."""
    rng = np.random.default_rng(rng)
    out = [signflip_pvalue(Dpairs[:, j], n_flips=n_flips, rng=rng)[:2] for j in range(Dpairs.shape[1])]
    p = np.array([o[0] for o in out])
    rej, padj = bh_fdr(p, 0.05)
    p_omni = float(min(1.0, p.min() * len(p)))           # Bonferroni on the family for the Holm layer
    return dict(names=names, mean_D=[o[1] for o in out], p=p, p_bh=padj, reject=rej, p_omnibus=p_omni)


def confirmatory(p_h1, p_h2, p_h3, alpha=0.05):
    rej, adj = holm([p_h1, p_h2, p_h3], alpha)
    return dict(reject=dict(zip(["H1", "H2", "H3"], rej.tolist())), p_holm=dict(zip(["H1", "H2", "H3"], adj.tolist())))
