"""Figures for the estimator-validation study (E1, E2, E2b, E3). Colour-blind-safe palette (Okabe-Ito)."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

# ---------------- E1
E1 = json.load(open(f"{R}/E1.json")); lags = E1["lags"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for a, key, ttl in zip(ax, ("linear", "quadratic"), ("Linear coupling", "Nonlinear coupling (V ~ x², zero linear correlation)")):
    e = E1[key]
    a.plot(lags, e["ksg"], "-o", ms=3.5, color=BLUE, label="KSG (JIDT, k=4)")
    a.plot(lags, e["gauss"], "-s", ms=3.5, color=ORANGE, label="Gaussian (JIDT)")
    a.axhline(e["surr_max_p95"], color=GREY, ls="--", lw=1, label="FWER 95% null (max over lags)")
    a.axvline(E1["true_peak"], color=RED, ls=":", lw=1.5, label="planted lag (−4)")
    a.set_title(ttl, fontsize=10); a.set_xlabel("lag τ (frames @30 Hz); τ<0 = visual leads"); a.set_ylabel("I(A$_t$;V$_{t+τ}$) [nats]")
ax[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{F}/E1_lag_recovery.png", dpi=200); plt.close(fig)

# ---------------- E3
E3 = json.load(open(f"{R}/E3.json")); D3 = json.load(open(f"{R}/E3_diag.json"))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
u = E3["u"]
ax[0].plot(u, E3["te_AtoV"], "-o", color=BLUE, label="TE A→V"); ax[0].plot(u, E3["te_VtoA"], "-s", color=ORANGE, label="TE V→A")
ax[0].axvline(E3["delay_true"], color=RED, ls=":"); ax[0].set_title("Directed coupling A→V (delay 3)", fontsize=10)
ax[0].set_xlabel("source delay u (frames)"); ax[0].set_ylabel("TE [nats]"); ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(E3["mi_lags"], E3["mi"], "-o", ms=3.5, color=GREEN); ax[1].axvline(E3["delay_true"], color=RED, ls=":")
ax[1].set_title("Lagged MI, same data: peaks at +3/+4,\nbut cannot separate directed vs common drive", fontsize=10); ax[1].set_xlabel("lag τ"); ax[1].set_ylabel("I(A$_t$;V$_{t+τ}$)")
c = D3["common_drive"]
ax[2].plot(u, c["te_AtoV"], "-o", color=BLUE, label="TE A→V"); ax[2].plot(u, c["te_VtoA"], "-s", color=ORANGE, label="TE V→A")
ax[2].set_title("Common drive, NO causal arrow:\nTE still 'points' V→A (precedence)", fontsize=10); ax[2].set_xlabel("source delay u"); ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{F}/E3_transfer_entropy.png", dpi=200); plt.close(fig)

# ---------------- E2
rows = sum([json.load(open(f)) for f in sorted(glob.glob(f"{R}/E2/part*.json"))], [])
n = len(rows)
if n:
    from scipy.stats import beta
    names = [("p_naive", "Naive frame\npermutation"), ("p_circ", "Circular shift\n(no Theiler)"), ("p_circT", "Circular shift\n+ Theiler (ours)")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    stats = {}
    for i, (k, lab) in enumerate(names):
        x = int(sum(r[k] <= 2/30 + 1e-9 for r in rows))
        lo = beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0; hi = beta.ppf(0.975, x + 1, n - x)
        stats[k] = (x, n, x / n, lo, hi)
        ax.errorbar(i, x / n, yerr=[[x / n - lo], [hi - x / n]], fmt="o", color=[RED, ORANGE, BLUE][i], capsize=4)
    ax.axhline(2/30, color=GREY, ls="--"); ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in names], fontsize=9)
    ax.set_ylabel("false-positive rate at level 6.7%\n(p ≤ 2/30; S=29 surrogates)"); ax.set_ylim(0, max(0.35, max(v[4] for v in stats.values()) + .03))
    ax.set_title(f"Calibration on independent autocorrelated signals (n={n})", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/E2_calibration.png", dpi=200); plt.close(fig)
    json.dump({k: dict(rejections=v[0], reps=v[1], rate=v[2], ci95=[v[3], v[4]]) for k, v in stats.items()} |
              {"sd_surrogate_mean": {k: float(np.mean([r[k] for r in rows])) for k in ("sd_naive", "sd_circ", "sd_circT")}},
              open(f"{R}/E2_summary.json", "w"), indent=1)
    for k, v in stats.items():
        print(f"{k:9s} FPR {v[0]}/{v[1]} = {v[2]:.3f}  95% CI [{v[3]:.3f}, {v[4]:.3f}]")
    print("mean SD of surrogate MI distribution:", {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("sd_naive", "sd_circ", "sd_circT")})

# ---------------- E2b (shared recording-level state, no temporal coupling)
import glob as _g
rb = sum([json.load(open(f)) for f in sorted(_g.glob(f"{R}/E2b/part*.json"))], [])
if rb:
    from scipy.stats import beta as _b
    n = len(rb); fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for i, (k, lab, col) in enumerate([("p_naive", "Naive frame\npermutation", RED), ("p_circT", "Circular shift\n+ Theiler (ours)", BLUE)]):
        x = int(sum(r[k] <= 0.05 for r in rb)); lo = _b.ppf(.025, x, n - x + 1) if x else 0; hi = _b.ppf(.975, x + 1, n - x) if x < n else 1
        ax.errorbar(i, x / n, yerr=[[x / n - lo], [hi - x / n]], fmt="o", color=col, capsize=4)
    ax.axhline(0.05, color=GREY, ls="--"); ax.set_xticks([0, 1]); ax.set_xticklabels(["Naive frame\npermutation", "Circular shift\n+ Theiler (ours)"], fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_ylabel("false-positive rate at α=0.05")
    ax.set_title(f"Null: shared recording-level state,\nno temporal coupling (n={n})", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/E2b_between_recording_confound.png", dpi=200); plt.close(fig)
