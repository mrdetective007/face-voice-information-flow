"""Thin, tested wrapper around the official JIDT 1.6.1 jar (lib/infodynamics.jar) via JPype.

Every information-theoretic quantity in this project is computed by a JIDT class.
Python only (a) arranges data, (b) builds surrogates, (c) does non-information-theoretic statistics.

Lag convention (PREREG s3): pairs are (A_t, V_{t+tau}); tau < 0 => visual sample precedes audio (visual leads).
"""
import os
import numpy as np
import jpype
import jpype.imports

def _find_jar():
    """JIDT jar lookup: $JIDT_JAR, ../lib/infodynamics.jar, ../infodynamics.jar, ./infodynamics.jar."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("JIDT_JAR", ""), os.path.join(here, "..", "lib", "infodynamics.jar"),
             os.path.join(here, "..", "infodynamics.jar"), os.path.join(here, "infodynamics.jar")]
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError("infodynamics.jar not found. Put it in <project>/lib/ or set JIDT_JAR. Tried: " + str(cands))


_JAR = _find_jar()


def start_jvm():
    if not jpype.isJVMStarted():
        jpype.startJVM(jpype.getDefaultJVMPath(), "-ea", f"-Djava.class.path={_JAR}")


start_jvm()
from infodynamics.measures.continuous.kraskov import (  # noqa: E402
    MutualInfoCalculatorMultiVariateKraskov1 as _MI_KSG,
    TransferEntropyCalculatorMultiVariateKraskov as _TE_KSG_MV,
    TransferEntropyCalculatorKraskov as _TE_KSG_UV,
)
from infodynamics.measures.continuous.gaussian import (  # noqa: E402
    MutualInfoCalculatorMultiVariateGaussian as _MI_GAUSS,
    TransferEntropyCalculatorGaussian as _TE_GAUSS,
)

_J2 = jpype.JArray(jpype.JDouble, 2)
_J1 = jpype.JArray(jpype.JDouble, 1)


def _as2d(a):
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(-1, 1) if a.ndim == 1 else a


# ----------------------------------------------------------------------------
# Lag-aligned pair construction
# ----------------------------------------------------------------------------
def lagged_pairs(A_list, V_list, tau):
    """Return list of (a, v) arrays, one per contiguous run of fully-valid (A_t, V_{t+tau}) pairs.

    A_list/V_list: lists of (n_r, d) arrays (NaN = invalid), same length n_r per recording.
    Pairs never straddle a recording boundary or an invalid gap. NOTE: mi() stacks all runs into ONE JIDT
    observation set (the 1.6.1 jar refuses multiple sets with DYN_CORR_EXCL), so the Theiler window acts on the
    stacked index and over-excludes up to W points at each run boundary (conservative).
    """
    out = []
    for A, V in zip(A_list, V_list):
        n = A.shape[0]
        lo, hi = max(0, -tau), min(n, n - tau)
        if hi - lo < 2:
            continue
        a, v = A[lo:hi], V[lo + tau: hi + tau]
        ok = ~(np.isnan(a).any(1) | np.isnan(v).any(1))
        # split into contiguous True runs
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        cuts = np.flatnonzero(np.diff(idx) > 1) + 1
        for run in np.split(idx, cuts):
            if run.size >= 2:
                out.append((a[run], v[run]))
    return out


def circ_shift(V_list, shifts):
    """Circularly shift each recording's V by its own shift (V'[t] = V[(t+s) mod n])."""
    return [np.roll(V, -int(s), axis=0) for V, s in zip(V_list, shifts)]


def draw_shifts(n_list, max_lag, theiler, rng):
    """Circular-shift amounts, uniform in [m, n-m] per recording (PREREG s5.1), m = max_lag + W + 1.
    PREREG v1.3: real utterances are 40-130 frames, so for SHORT recordings (n < 2m) the margin is reduced to
    m = max(W + 1, n // 3). Consequence: at the largest |tau| a surrogate shift can partly re-align true coupling,
    which RAISES the surrogate null (conservative: loses power, never inflates false positives)."""
    out = []
    for n in n_list:
        m = max_lag + theiler + 1
        if n < 2 * m:
            m = max(theiler + 1, n // 3)
        out.append(int(rng.integers(m, n - m + 1)))
    return out


# ----------------------------------------------------------------------------
# Mutual information
# ----------------------------------------------------------------------------
def mi(pairs, estimator="ksg", k=4, theiler=0, seed=None, threads=1, noise=None):
    """Average MI (nats) over all pairs; each (a, v) run is one JIDT observation set."""
    if not pairs:
        return np.nan
    da, dv = pairs[0][0].shape[1], pairs[0][1].shape[1]
    if estimator == "ksg":
        c = _MI_KSG()
        c.setProperty("k", str(k))
        c.setProperty("NUM_THREADS", str(threads))
        if theiler > 0:
            c.setProperty("DYN_CORR_EXCL", str(int(theiler)))
        if noise is not None:                       # tie-breaking noise (JIDT default 1e-8); relevant for AU point masses
            c.setProperty("NOISE_LEVEL_TO_ADD", str(float(noise)))
        if seed is not None:
            try:
                c.setProperty("NOISE_SEED", str(int(seed)))
            except Exception:
                pass
    elif estimator == "gaussian":
        c = _MI_GAUSS()
    else:
        raise ValueError(estimator)
    c.initialise(da, dv)
    # NOTE (verified empirically on the official JIDT 1.6.1 jar in lib/infodynamics.jar): this build raises
    # "Addition of multiple observation sets is not currently supported with property DYN_CORR_EXCL set".
    # KSG does not use time order except through the Theiler window, so we stack all pairs into ONE set.
    # Consequence: the exclusion window is applied on the stacked index; at most W points next to each
    # run boundary are over-excluded (conservative, never anti-conservative).
    a_all = np.concatenate([a for a, _ in pairs], axis=0)
    v_all = np.concatenate([v for _, v in pairs], axis=0)
    c.setObservations(_J2(a_all), _J2(v_all))
    return float(c.computeAverageLocalOfObservations())


def lagged_mi_profile(A_list, V_list, lags, **kw):
    return np.array([mi(lagged_pairs(A_list, V_list, t), **kw) for t in lags])


def surrogate_profile(A_list, V_list, lags, shifts, **kw):
    """One surrogate lag profile using a COMMON set of recording-level shifts across lags
    (so the max over lags is a calibrated FWER statistic; PREREG s5.3 H2)."""
    Vs = circ_shift(V_list, shifts)
    return lagged_mi_profile(A_list, Vs, lags, **kw)


# ----------------------------------------------------------------------------
# Transfer entropy  TE_{X->Y}(u) = I(Y_{t+1}; X_{t+1-u} | Y_t^{(k,tau_e)})
# ----------------------------------------------------------------------------
def te_univariate(x_list, y_list, u=1, k=1, tau_e=1, estimator="ksg", knn=4,
                  auto_embed=False, kmax=5, taumax=4, theiler=0, seed=None):
    """TE x->y with JIDT univariate calculator; one observation set per recording.
    auto_embed=True => JIDT Ragwitz criterion picks (k, tau_e) from destination history only."""
    if estimator == "ksg":
        c = _TE_KSG_UV()
        c.setProperty("k", str(knn))
        if theiler > 0:
            c.setProperty("DYN_CORR_EXCL", str(int(theiler)))
        if seed is not None:
            try:
                c.setProperty("NOISE_SEED", str(int(seed)))
            except Exception:
                pass
    else:
        c = _TE_GAUSS()
    if auto_embed:
        # JIDT Ragwitz criterion picks (k, tau_e) from DESTINATION history only; delay u is set via property
        c.setProperty("DELAY", str(int(u)))
        c.setProperty("AUTO_EMBED_METHOD", "RAGWITZ_DEST_ONLY")
        c.setProperty("AUTO_EMBED_K_SEARCH_MAX", str(kmax))
        c.setProperty("AUTO_EMBED_TAU_SEARCH_MAX", str(taumax))
        c.initialise()
    else:
        # BUGFIX (found by regression cross-check): initialise(int k) silently overrides the k_HISTORY
        # property. Use the explicit signature initialise(k, k_tau, l, l_tau, delay) so that dest history k,
        # embedding delay tau_e and source-dest delay u are exactly what we ask for.
        c.initialise(int(k), int(tau_e), 1, 1, int(u))
    c.startAddObservations()
    for x, y in zip(x_list, y_list):
        c.addObservations(_J1(np.asarray(x, float).ravel()), _J1(np.asarray(y, float).ravel()))
    c.finaliseAddObservations()
    val = float(c.computeAverageLocalOfObservations())
    kh = int(float(str(c.getProperty("k_HISTORY"))))
    te = int(float(str(c.getProperty("k_TAU"))))
    return val, kh, te


# ----------------------------------------------------------------------------
# Autocorrelation, integrated autocorrelation time, effective sample size
# ----------------------------------------------------------------------------
def tau_int(series_list, max_lag=60):
    """Integrated autocorrelation time of a feature pooled over recordings (within-recording
    autocovariances only; Geyer initial-positive-sequence truncation). Returns (tau_int, rho)."""
    num = np.zeros(max_lag + 1)
    cnt = np.zeros(max_lag + 1)
    for x in series_list:
        x = np.asarray(x, float).ravel()
        x = x - np.nanmean(x)
        n = x.size
        for m in range(0, min(max_lag, n - 1) + 1):
            p = x[: n - m] * x[m:]
            p = p[~np.isnan(p)]
            num[m] += p.sum()
            cnt[m] += p.size
    rho = (num / np.maximum(cnt, 1)) / (num[0] / max(cnt[0], 1))
    s = 1.0
    for m in range(1, max_lag, 2):
        pair = rho[m] + rho[m + 1]
        if pair <= 0:
            break
        s += 2 * pair
    return max(s, 1.0), rho


def pick_theiler(series_by_pc, cap=15):
    """PREREG s4: W = max over PCs of ceil(2*tau_int), capped."""
    taus = [tau_int(s)[0] for s in series_by_pc]
    return int(min(cap, np.ceil(2 * max(taus)))), taus


# ----------------------------------------------------------------------------
# Differential entropy (Kozachenko-Leonenko), nats  -- RQ1 marginal entropies
# ----------------------------------------------------------------------------
def entropy_kl(x, k=4):
    from infodynamics.measures.continuous.kozachenko import EntropyCalculatorMultiVariateKozachenko as _H
    x = _as2d(x)
    x = x[~np.isnan(x).any(1)]
    c = _H()
    c.setProperty("k", str(k))
    c.initialise(x.shape[1])
    c.setObservations(_J2(x))
    return float(c.computeAverageLocalOfObservations())
