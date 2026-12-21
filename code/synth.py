"""Ground-truth simulators for estimator validation (Experiments E1-E3).

Latent 'articulatory' drive x_t: resonant AR(2) at 4.5 Hz on the 30 Hz clock (syllable-rate oscillation,
period ~6.7 frames) -> strongly autocorrelated with oscillatory side-lobes, mimicking speech articulation.
"""
import numpy as np

FS = 30.0


def ar2_resonant(n, rng, f0=4.5, r=0.9, burn=200):
    th = 2 * np.pi * f0 / FS
    a1, a2 = 2 * r * np.cos(th), -r * r
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(2, n + burn):
        x[t] = a1 * x[t - 1] + a2 * x[t - 2] + e[t]
    x = x[burn:]
    return x / x.std()


def sim_shared_drive(n_rec=40, n=90, lead=4, coupling="linear", noise=0.7, null=False, rng=None):
    """Visual leads audio by `lead` frames: V_t reflects x_{t+lead}, A_t reflects x_t.
    => I(A_t; V_{t+tau}) peaks at tau = -lead.  null=True: V driven by an INDEPENDENT latent (same dynamics)."""
    rng = np.random.default_rng(rng)
    A_list, V_list = [], []
    for _ in range(n_rec):
        x = ar2_resonant(n + lead, rng)
        z = ar2_resonant(n + lead, rng) if null else x
        xa = x[:n]
        xv = z[lead: lead + n]
        if coupling == "linear":
            gv = [xv, 0.5 * xv]
        elif coupling == "quadratic":          # zero linear correlation with x: Gaussian estimator is blind
            gv = [xv ** 2 - 1, np.abs(xv)]
        else:
            raise ValueError(coupling)
        A = np.column_stack([xa + noise * rng.standard_normal(n),
                             np.tanh(1.5 * xa) + noise * rng.standard_normal(n)])
        V = np.column_stack([g + noise * rng.standard_normal(n) for g in gv])
        A_list.append(A)
        V_list.append(V)
    return A_list, V_list


def sim_directed(n_rec=40, n=90, delay=3, c=0.7, noise=0.5, rng=None):
    """A autonomous resonant process; V_{t+1} = 0.5 V_t + c * A_{t+1-delay} + noise.
    Ground truth: TE_{A->V}(u) peaks at u = delay; TE_{V->A} ~ 0 for all u."""
    rng = np.random.default_rng(rng)
    A_list, V_list = [], []
    for _ in range(n_rec):
        a = ar2_resonant(n + 10, rng)
        v = np.zeros(n + 10)
        for t in range(delay, n + 9):
            v[t + 1] = 0.5 * v[t] + c * a[t + 1 - delay] + noise * rng.standard_normal()
        A_list.append(a[10:].reshape(-1, 1))
        V_list.append(v[10:].reshape(-1, 1))
    return A_list, V_list
