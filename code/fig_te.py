"""TE figure: auto-embedded (different k per direction) vs matched-embedding (R9). usage: python fig_te.py DIR_TE DIR_TE_MATCHED OUT_PNG"""
import json, sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
a, m = (json.load(open(os.path.join(d, "te_group.json"))) for d in sys.argv[1:3]); u = np.array(a["delays"])
c = dict(v="#2a78d6", a="#eb6834", ink="#0b0b0b", sec="#52514e", grid="#e4e3df")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor="#fcfcfb")
for s, J, t in ((ax[0], a, "A. Auto-embedded: history length differs by direction"), (ax[1], m, "B. Matched embedding (k=3, spacing 1) in both directions")):
    for k, col, lab in (("VtoA", c["v"], "face → voice"), ("AtoV", c["a"], "voice → face")):
        mu, se = np.array(J[k]["D_mean"]), np.array(J[k]["D_sem"]); s.plot(u, mu, color=col, lw=2, marker="o", ms=4, label=lab); s.fill_between(u, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=.15, lw=0)
    s.axhline(0, color=c["sec"], lw=.8); s.set_title(t, loc="left", fontsize=10.5, color=c["ink"]); s.set_xlabel("source delay (frames; 1 frame = 33 ms)", color=c["sec"]); s.set_ylabel("corrected TE (nats)", color=c["sec"])
    s.set_facecolor("#fcfcfb"); s.grid(axis="y", color=c["grid"], lw=.6); s.tick_params(colors=c["sec"]); s.legend(frameon=False, fontsize=9)
    for k in ("top", "right"): s.spines[k].set_visible(False)
plt.tight_layout(rect=(0, 0.05, 1, 1)); fig.text(0.5, 0.012, "Exploratory: pre-registered feasibility gate failed. Net direction in A disappears in B (mean net −0.0015 nats, two-sided p = 0.31).", ha="center", fontsize=9, color=c["sec"])

plt.savefig(sys.argv[3], dpi=170, facecolor="#fcfcfb"); print("wrote", sys.argv[3])
