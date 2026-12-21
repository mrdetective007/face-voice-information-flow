"""R4 figure: dynamic-AU (primary) vs static-AU lag profiles. usage: python fig_static_compare.py DIR_DYN DIR_STATIC OUT_PNG"""
import json, glob, pickle, sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import group_stats as G
def load(d):
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "actor_*.pkl")))]
    Dm = np.array([G.corrected(r["all"]["obs"], r["all"]["sur"]) for r in R]); Dx = np.array([G.corrected(r["mm"]["obs"], r["mm"]["sur"]) for r in R])
    DN = np.array([G.corrected(r["normal7"]["obs"], r["normal7"]["sur"]) for r in R]); DS = np.array([G.corrected(r["strong7"]["obs"], r["strong7"]["sur"]) for r in R])
    return Dm, Dm - Dx, DN, DS
lags = np.arange(-12, 13); sem = lambda M: M.std(0, ddof=1) / np.sqrt(M.shape[0])
dyn, sta = load(sys.argv[1]), load(sys.argv[2]); c = dict(d="#2a78d6", s="#eb6834", ink="#0b0b0b", sec="#52514e", grid="#e4e3df")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), facecolor="#fcfcfb")
for a, i, t in ((ax[0], 0, "A. Total coupling vs lag"), (ax[1], 1, "B. Take-specific coupling (matched − mismatched)")):
    for D, col, lab in ((dyn[i], c["d"], "Dynamic AU model (primary)"), (sta[i], c["s"], "Static AU model (R4)")):
        m = D.mean(0); a.plot(lags, m, color=col, lw=2, marker="o", ms=3.5, label=lab); a.fill_between(lags, m - 1.96 * sem(D), m + 1.96 * sem(D), color=col, alpha=.15, lw=0)
    a.axvline(0, color=c["sec"], lw=.8, ls=":"); a.set_title(t, loc="left", fontsize=10.5, color=c["ink"]); a.set_xlabel("lag τ (frames); τ<0: face first", color=c["sec"]); a.set_ylabel("corrected MI (nats)", color=c["sec"])
ax[0].legend(frameon=False, fontsize=8.5)
b = ax[2]
for (DN, DS), col, lab in (((dyn[2], dyn[3]), c["d"], "Dynamic"), ((sta[2], sta[3]), c["s"], "Static")):
    d = (DS - DN); m = d.mean(0); b.plot(lags, m, color=col, lw=2, marker="o", ms=3.5, label=lab); b.fill_between(lags, m - 1.96 * sem(d), m + 1.96 * sem(d), color=col, alpha=.15, lw=0)
b.axhline(0, color=c["sec"], lw=.8); b.set_title("C. Strong − normal intensity (H3)", loc="left", fontsize=10.5, color=c["ink"]); b.set_xlabel("lag τ (frames)", color=c["sec"]); b.legend(frameon=False, fontsize=8.5)
for s in ax:
    s.set_facecolor("#fcfcfb"); s.grid(axis="y", color=c["grid"], lw=.6); s.tick_params(colors=c["sec"])
    for k in ("top", "right"): s.spines[k].set_visible(False)
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=170, facecolor="#fcfcfb"); print("wrote", sys.argv[3])
