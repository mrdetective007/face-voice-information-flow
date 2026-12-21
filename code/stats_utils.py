"""Non-information-theoretic statistics: multiplicity control and actor-level inference.
(Information-theoretic quantities themselves always come from JIDT, see jidt_wrap.py.)"""
import numpy as np


def bh_fdr(p, q=0.05):
    """Benjamini-Hochberg (1995). Returns (reject mask, adjusted p-values)."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    out = np.empty(n)
    out[order] = adj
    return out <= q, out


def holm(p, alpha=0.05):
    """Holm (1979) step-down. Returns (reject mask, adjusted p)."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((n - np.arange(n)) * p[order])
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adj = np.empty(n)
    adj[order] = adj_sorted
    return adj <= alpha, adj


def signflip_pvalue(d, n_flips=100_000, rng=None, alternative="greater"):
    """Random-effects test over actors: under H0 each per-actor corrected statistic d_a is
    symmetric about 0, so the sign of every d_a can be flipped. Exact if 2^n <= n_flips."""
    rng = np.random.default_rng(rng)
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = d.size
    obs = d.mean()
    if 2 ** n <= n_flips:
        signs = (((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(float)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_flips, n))
    null = (signs * d).mean(1)
    if alternative == "greater":
        p = (1 + (null >= obs - 1e-15).sum()) / (1 + null.size)
    elif alternative == "two-sided":
        p = (1 + (np.abs(null) >= abs(obs) - 1e-15).sum()) / (1 + null.size)
    else:
        raise ValueError(alternative)
    return float(p), float(obs)


def surrogate_pvalue(obs, surr):
    """One-sided empirical p with the +1 correction (Phipson & Smyth 2010)."""
    surr = np.asarray(surr, float)
    return float((1 + (surr >= obs).sum()) / (1 + surr.size))


def gaussian_surrogate_pvalue(obs, surr):
    """Small-S fallback: fit N(mu, sd) to surrogates, one-sided tail."""
    from scipy.stats import norm
    mu, sd = np.mean(surr), np.std(surr, ddof=1)
    return float(norm.sf((obs - mu) / sd))


def cluster_bootstrap_peak(profiles, lags, n_boot=10_000, rng=None):
    """profiles: (n_actors, n_lags). Resample ACTORS with replacement; return peak lag CI.
    Peak = argmax of the actor-mean profile."""
    rng = np.random.default_rng(rng)
    profiles = np.asarray(profiles, float)
    na = profiles.shape[0]
    lags = np.asarray(lags)
    peaks = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, na, na)
        peaks[b] = lags[np.argmax(profiles[idx].mean(0))]
    return lags[np.argmax(profiles.mean(0))], np.percentile(peaks, [2.5, 97.5]), peaks
