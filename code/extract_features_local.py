#!/usr/bin/env python3
"""Audio + AU feature extraction for RAVDESS (PREREG section 2). Needs the RAVDESS videos locally.

Prereqs:  pip install numpy pandas librosa      ffmpeg on PATH      OpenFace 2.2 (FeatureExtraction) built/installed
Step 1 (OpenFace, ~1-3 h for 1440 clips; only AU outputs are needed):
    python extract_features_local.py openface --ravdess /path/to/RAVDESS --of-bin /path/to/FeatureExtraction --of-out of_csv
Step 2 (features -> one compact file, a few MB):
    python extract_features_local.py features --ravdess /path/to/RAVDESS --of-out of_csv --out ravdess_features.csv.gz
Step 2 also writes <out>_exclusions.csv (clips dropped by the validity rules).

RAVDESS layout expected: any directory tree containing files named 01-01-EE-II-SS-RR-AA.mp4
(modality 01 = audio-visual, vocal channel 01 = speech).  Video-only (02-...) and audio-only (03-...) are ignored.
"""
import argparse, glob, os, subprocess, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F


def av_speech_files(root):
    files = [p for p in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True)]
    keep = []
    for p in files:
        m = F.parse_name(p)
        if m and m["modality"] == 1 and m["vocal"] == 1:
            keep.append((p, m))
    return sorted(keep, key=lambda x: x[1]["rec"])


def run_openface(a):
    os.makedirs(a.of_out, exist_ok=True)
    items = av_speech_files(a.ravdess)
    print(f"{len(items)} AV-speech clips found (expect 1440)")
    for i, (p, m) in enumerate(items):
        csv = os.path.join(a.of_out, m["rec"] + ".csv")
        if os.path.exists(csv):
            continue
        # -aus => only AU intensity/presence + the basic columns (timestamp, confidence, success)
        subprocess.run([a.of_bin, "-f", p, "-out_dir", a.of_out, "-aus"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if i % 50 == 0:
            print(f"  OpenFace {i}/{len(items)}")


def _one(args):
    p, m, csv = args
    try:
        df, status = F.build_recording(m, F.load_audio_from_video(p), F.read_openface(csv))
    except Exception as e:  # report, never silently drop
        df, status = None, f"error:{type(e).__name__}:{e}"
    return m["rec"], df, status


def run_features(a):
    import multiprocessing as mp
    items = av_speech_files(a.ravdess)
    jobs, excl = [], []
    for p, m in items:
        csv = os.path.join(a.of_out, m["rec"] + ".csv")
        (jobs.append((p, m, csv)) if os.path.exists(csv) else excl.append(dict(rec=m["rec"], reason="no_openface_csv")))
    frames = []
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for i, (rec, df, status) in enumerate(pool.imap(_one, jobs, chunksize=4)):
            (frames.append(df) if df is not None else excl.append(dict(rec=rec, reason=status)))
            if i % 50 == 0:
                print(f"  features {i}/{len(jobs)}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(a.out, index=False, compression="gzip")
    pd.DataFrame(excl, columns=["rec", "reason"]).to_csv(os.path.abspath(a.out).replace(".csv.gz", "") + "_exclusions.csv", index=False)
    print(f"wrote {a.out}: {out['rec'].nunique()} recordings, {len(out)} frames; excluded {len(excl)} (exclusions.csv)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("openface"); o.add_argument("--ravdess", required=True); o.add_argument("--of-bin", required=True); o.add_argument("--of-out", default="of_csv")
    f = sp.add_parser("features"); f.add_argument("--ravdess", required=True); f.add_argument("--of-out", default="of_csv"); f.add_argument("--out", default="ravdess_features.csv.gz"); f.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    run_openface(a) if a.cmd == "openface" else run_features(a)
