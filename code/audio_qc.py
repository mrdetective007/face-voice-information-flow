#!/usr/bin/env python3
"""AUDIO-ONLY quality control (no face data, no cross-modal statistic is computed here).
Purpose: choose the minimum-speech-length rule from the DURATION DISTRIBUTION before any audio-face analysis (PREREG v1.3).
Run:  python code/audio_qc.py --ravdess dataset/Video_Speech_Dataset --out results/audio_qc.csv --procs 4
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

FPS = 30000 / 1001


def one(path):
    m = F.parse_name(path)
    try:
        y = F.load_audio_from_video(path)
        dur = len(y) / F.SR
        reg = F.speech_region_seconds(y)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        clip = float(np.mean(np.abs(y) > 0.99))
        if reg is None:
            return {**m, "dur": dur, "sp_start": np.nan, "sp_end": np.nan, "sp_frames": 0, "peak": peak, "clip_frac": clip, "err": "no_speech"}
        return {**m, "dur": dur, "sp_start": reg[0], "sp_end": reg[1], "sp_frames": int(round((reg[1] - reg[0]) * FPS)),
                "n_video_frames": int(round(dur * FPS)), "peak": peak, "clip_frac": clip, "err": ""}
    except Exception as e:
        return {**m, "err": f"{type(e).__name__}:{e}"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ravdess", required=True); ap.add_argument("--out", default="results/audio_qc.csv"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    files = [p for p in glob.glob(os.path.join(a.ravdess, "**", "*.mp4"), recursive=True)]
    files = sorted(p for p in files if (F.parse_name(p) or {}).get("modality") == 1 and F.parse_name(p)["vocal"] == 1)
    print(f"{len(files)} AV-speech clips (expect 1440)", flush=True)
    import multiprocessing as mp
    rows = []
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap(one, files, chunksize=8)):
            rows.append(r)
            if i % 100 == 0: print(f"  {i}/{len(files)}", flush=True)
    df = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); df.to_csv(a.out, index=False)
    ok = df[df.err == ""]
    print(f"\nclips ok {len(ok)}/{len(df)}; errors {int((df.err != '').sum())}")
    print("speech frames  quantiles 0/5/25/50/75/95/100:", np.percentile(ok.sp_frames, [0, 5, 25, 50, 75, 95, 100]).round(0).tolist())
    for thr in (30, 35, 40, 45, 50, 60):
        print(f"  keep if >= {thr} frames: {int((ok.sp_frames >= thr).sum())}/{len(ok)} ({100*(ok.sp_frames>=thr).mean():.1f}%)")
    print("by emotion (median frames):", ok.groupby("emotion_name").sp_frames.median().round(0).to_dict())
    print("clipping >1% of samples:", int((ok.clip_frac > 0.01).sum()))


if __name__ == "__main__":
    main()
