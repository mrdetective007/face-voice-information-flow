"""SYNTHETIC RAVDESS-shaped feature table with PLANTED ground truth (pipeline test ONLY, never a result).
Planted: visual lead 4 frames (normal) / 3 frames (strong, stronger coupling); AU25,AU12 coupled to audio, AU01/AU04 independent.
Per-actor random scale/offset (tests z-scoring). Same schema as extract_features_local.py output."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import synth
EMO = {1:"neutral",2:"calm",3:"happy",4:"sad",5:"angry",6:"fearful",7:"disgust",8:"surprised"}

def make(n_actors=24, seed=0, lead_normal=4, lead_strong=3, noise_normal=0.9, noise_strong=0.6, nmin=78, nmax=112):
    rng = np.random.default_rng(seed); rows = []
    for a in range(1, n_actors + 1):
        sc = rng.uniform(0.6, 1.8, 10); off = rng.normal(0, 2, 10)
        for emo in range(1, 9):
            for inten in ((1,) if emo == 1 else (1, 2)):
                for st in (1, 2):
                    for rep in (1, 2):
                        n = int(rng.integers(nmin, nmax)); strong = inten == 2
                        lead = lead_strong if strong else lead_normal; nz = noise_strong if strong else noise_normal
                        x = synth.ar2_resonant(n + lead, rng); xa = x[:n]; xv = x[lead:lead + n]
                        w = lambda: rng.standard_normal(n)
                        aud = [20*np.log10(1e-3+np.exp(0.5*xa))+nz*w()*6, np.log(1500+300*xa)+nz*0.3*w(), np.log(1200+150*xa**2)+nz*0.3*w(), 8*xa+nz*8*w()]
                        f0 = 7.5 + 0.2 * synth.ar2_resonant(n, rng)
                        zf = synth.ar2_resonant(n, rng); zg = synth.ar2_resonant(n, rng)
                        au = [zf+0.0*w(), zg, 0.5*xv+nz*0.8*w(), 0.8*xv+nz*0.6*w(), np.exp(0.8*xv)+nz*0.5*w()]
                        cols = dict(logF0=f0, rms_db=aud[0], log_centroid=aud[1], log_bandwidth=aud[2], mfcc1=aud[3],
                                    AU01_r=au[0], AU04_r=au[1], AU06_r=au[2], AU12_r=au[3], AU25_r=au[4])
                        rec = f"01-01-{emo:02d}-{inten:02d}-{st:02d}-{rep:02d}-{a:02d}"
                        d = pd.DataFrame(cols)
                        for i, c in enumerate(d.columns): d[c] = d[c] * sc[i] + off[i]
                        d["t"] = np.arange(n) / 30; d["frame"] = np.arange(n); d["rec"] = rec; d["actor"] = a; d["emotion"] = emo
                        d["emotion_name"] = EMO[emo]; d["intensity"] = "strong" if strong else "normal"; d["statement"] = st; d["repetition"] = rep
                        rows.append(d)
    return pd.concat(rows, ignore_index=True)

if __name__ == "__main__":
    n_act = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    df = make(n_act, nmin=int(sys.argv[3]) if len(sys.argv) > 3 else 78, nmax=int(sys.argv[4]) if len(sys.argv) > 4 else 112); out = sys.argv[2] if len(sys.argv) > 2 else "data/SYNTHETIC_features.csv.gz"
    df.to_csv(out, index=False, compression="gzip"); print(out, df.rec.nunique(), "recordings", len(df), "frames")
