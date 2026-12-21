"""PREREG s2.3-2.5: per-actor z-scoring, global PCA (90% variance, cap 3 components), recording arrays."""
import numpy as np
import pandas as pd
from features import AU_COLS, AUDIO_COLS

PCA_AUDIO = ["rms_db", "log_centroid", "log_bandwidth", "mfcc1"]   # F0 excluded from the dense state (PREREG s2.1)
PCA_FACE = AU_COLS
VAR_TARGET, D_MAX = 0.90, 3


def zscore_per_actor(df, cols):
    out = df.copy()
    for c in cols:
        g = out.groupby("actor")[c]
        out[c] = (out[c] - g.transform("mean")) / g.transform("std")
    return out


def fit_pca(df, cols, var=VAR_TARGET, dmax=D_MAX):
    X = df[cols].dropna().values
    X = X - X.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2 / (len(X) - 1)
    ratio = ev / ev.sum()
    d = int(min(dmax, np.searchsorted(np.cumsum(ratio), var) + 1))
    comps = Vt[:d].copy()
    for i in range(d):                                    # sign convention: largest |loading| positive
        if comps[i][np.argmax(np.abs(comps[i]))] < 0:
            comps[i] *= -1
    return dict(cols=cols, mean=df[cols].dropna().values.mean(0), comps=comps, ratio=ratio, d=d)


def project(df, pca):
    X = df[pca["cols"]].values
    Z = (X - pca["mean"]) @ pca["comps"].T
    Z[np.isnan(X).any(1)] = np.nan
    return Z


SILENCE_DB = -100.0   # PREREG v1.4: frames with rms_db <= -100 dB are numerical digital silence (floor artefact), not an acoustic state


def prepare(features_csv_or_df, silence_db=SILENCE_DB):
    df = pd.read_csv(features_csv_or_df) if isinstance(features_csv_or_df, str) else features_csv_or_df.copy()
    sil = df["rms_db"] <= silence_db                      # AUDIO-ONLY rule: invalidate ALL audio features on these frames
    df.loc[sil, AUDIO_COLS] = np.nan
    df = zscore_per_actor(df, AUDIO_COLS + AU_COLS)
    pa, pf = fit_pca(df, PCA_AUDIO), fit_pca(df, PCA_FACE)
    ZA, ZV = project(df, pa), project(df, pf)
    recs = {}
    for rec, g in df.groupby("rec", sort=True):
        idx = g.sort_values("frame").index
        pos = df.index.get_indexer(idx)
        r = g.iloc[0]
        recs[rec] = dict(actor=int(r.actor), emotion=int(r.emotion), intensity=r.intensity,
                         statement=int(r.statement), repetition=int(r.repetition),
                         A=ZA[pos], V=ZV[pos],
                         scalars_A=df.loc[idx, AUDIO_COLS].values, scalars_V=df.loc[idx, AU_COLS].values)
    return dict(recs=recs, pca_audio=pa, pca_face=pf, df=df)


def select(P, actor, cond="all"):
    """cond: 'all' | 'normal7' | 'strong7' (non-neutral emotions only, PREREG s5.3 H3)."""
    out = [r for r in P["recs"].values() if r["actor"] == actor]
    if cond == "normal7":
        out = [r for r in out if r["emotion"] != 1 and r["intensity"] == "normal"]
    elif cond == "strong7":
        out = [r for r in out if r["emotion"] != 1 and r["intensity"] == "strong"]
    return out


def build_mismatch(recs, rng, max_frames=None):
    """R1 negative control. For each recording i (audio A_i) choose a DIFFERENT recording j of the SAME actor with the SAME
    statement and SAME intensity but a different emotion; pair A_i with V_j, both aligned from speech-region start and truncated
    to the shorter. Same sentence => same utterance template; different emotion/take => different trial-specific articulation.
    Returns a list of dicts with keys A, V (arrays). Recordings without an eligible partner are skipped."""
    out = []
    for r in recs:
        cand = [o for o in recs if o is not r and o["statement"] == r["statement"] and o["intensity"] == r["intensity"]
                and o["emotion"] != r["emotion"]]
        if not cand:
            continue
        o = cand[int(rng.integers(len(cand)))]
        L = min(len(r["A"]), len(o["V"]))
        out.append(dict(A=r["A"][:L], V=o["V"][:L]))
    return out
