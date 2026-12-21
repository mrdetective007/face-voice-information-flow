"""Figure of the real-data lag profile (reads group.json + per-actor pkl). usage: python fig_real_main.py RESULTS_DIR OUT_PNG"""
import json, glob, pickle, sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import group_stats as G
d, out = sys.argv[1], sys.argv[2]
g = json.load(open(os.path.join(d, "group.json"))); lags = np.array(g["H2"]["lags"])
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "actor_*.pkl")))]
Dall = np.array([G.corrected(r["all"]["obs"], r["all"]["sur"]) for r in R])
Dmm = np.array([G.corrected(r["mm"]["obs"], r["mm"]["sur"]) for r in R]); Dtr = Dall - Dmm
C = dict(m="#2a78d6", x="#eb6834", t="#1baf7a", ink="#0b0b0b", sec="#52514e", grid="#e4e3df")
sem = lambda M: M.std(0, ddof=1) / np.sqrt(M.shape[0])
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="#fcfcfb")
a = ax[0]; a.set_facecolor("#fcfcfb")
for M, c, lab in [(Dall, C["m"], "Matched recordings (total within-recording coupling)"), (Dmm, C["x"], "Mismatched control (same actor, sentence, intensity; other emotion)"), (Dtr, C["t"], "Trial-specific = matched − mismatched")]:
    m = M.mean(0); a.plot(lags, m, color=c, lw=2, marker="o", ms=4, label=lab); a.fill_between(lags, m - 1.96 * sem(M), m + 1.96 * sem(M), color=c, alpha=0.15, lw=0)
a.axvline(0, color=C["sec"], lw=0.8, ls=":"); a.axvline(-3, color=C["t"], lw=0.8, ls="--")
a.annotate("peak at −3 frames\n(≈100 ms, face leads)", xy=(-3, Dall.mean(0)[9]), xytext=(1.5, 0.175), color=C["ink"], fontsize=9, arrowprops=dict(arrowstyle="-", color=C["sec"], lw=0.8))
a.set_xlabel("lag τ (frames; 1 frame = 33.4 ms).  τ<0: face precedes voice", color=C["sec"]); a.set_ylabel("surrogate-corrected MI (nats)", color=C["sec"])
a.set_title("A. Audio–face coupling vs lag (24 actors, mean ± 95% CI)", loc="left", fontsize=11, color=C["ink"])
a.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.0)); a.set_ylim(-0.005, 0.28)
b = ax[1]; b.set_facecolor("#fcfcfb"); ip = int(np.where(lags == -3)[0][0]); v = np.sort(Dall[:, ip])
b.barh(range(24), v, color=C["m"], height=0.7); b.axvline(0, color=C["sec"], lw=0.8)
b.set_yticks([]); b.set_xlabel("per-actor corrected MI at τ=−3 (nats)", color=C["sec"])
b.set_title(f"B. Every actor positive (24/24), min {v.min():.2f}, median {np.median(v):.2f}", loc="left", fontsize=11, color=C["ink"])
for s in (a, b):
    for k in ("top", "right"): s.spines[k].set_visible(False)
    s.grid(axis="y" if s is a else "x", color=C["grid"], lw=0.6); s.tick_params(colors=C["sec"])
plt.tight_layout(); plt.savefig(out, dpi=170, facecolor="#fcfcfb"); print("wrote", out)
