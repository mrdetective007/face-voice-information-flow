#!/usr/bin/env python3
"""Parallel, resumable OpenFace 2.2 runner (Windows). AU outputs only.

  python code/run_openface.py --ravdess dataset/Video_Speech_Dataset --of-dir OpenFace_2.2.0_win_x64 --out of_csv --procs 4
Options:
  --smoke          run ONE clip, validate the CSV, print AU/confidence stats, and stop (do this first)
  --mloc PATH      landmark model config relative to the OpenFace dir. Default = OpenFace default (CE-CLM; needs cen_patches_*.dat
                   from download_models.ps1). Fallback that works with the files you already have: model/main_clnf_general.txt
  --au-static      use OpenFace's static AU models (no running-median person calibration) -> for the sensitivity analysis
  --actors 1 2 3   restrict to some actors (for the sensitivity subset)
Everything is logged to <out>/run_log.txt. Existing non-empty CSVs are skipped (resume).
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F


def av_files(root, actors=None):
    out = []
    for p in glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True):
        m = F.parse_name(p)
        if m and m["modality"] == 1 and m["vocal"] == 1 and (not actors or m["actor"] in actors):
            out.append((os.path.abspath(p), m))
    return sorted(out, key=lambda x: x[1]["rec"])


def run_one(exe, cwd, video, out_dir, mloc, au_static):
    cmd = [exe, "-f", video, "-out_dir", out_dir, "-aus", "-q"]
    if mloc: cmd += ["-mloc", mloc]
    if au_static: cmd += ["-au_static"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return r.returncode, time.time() - t0, (r.stdout[-400:] + r.stderr[-400:])


def check_csv(path):
    import pandas as pd
    df = F.read_openface(path)
    ok = df[F.AU_COLS].notna().all(axis=1)
    raw = pd.read_csv(path); raw.columns = [c.strip() for c in raw.columns]
    return dict(rows=len(df), valid_frac=float(ok.mean()), conf_mean=float(raw["confidence"].mean()), fps=float(len(raw) / raw["timestamp"].iloc[-1]),
                au25=[float(raw["AU25_r"].min()), float(raw["AU25_r"].max())], au12=[float(raw["AU12_r"].min()), float(raw["AU12_r"].max())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess", required=True); ap.add_argument("--of-dir", required=True); ap.add_argument("--out", default="of_csv")
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--mloc", default=None); ap.add_argument("--au-static", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--actors", type=int, nargs="*", default=None)
    a = ap.parse_args()
    exe = os.path.abspath(os.path.join(a.of_dir, "FeatureExtraction.exe")); cwd = os.path.abspath(a.of_dir)
    if not os.path.isfile(exe): sys.exit(f"FeatureExtraction.exe not found in {a.of_dir}")
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    items = av_files(a.ravdess, set(a.actors) if a.actors else None)
    print(f"{len(items)} AV-speech clips", flush=True)
    log = open(os.path.join(out, "run_log.txt"), "a", encoding="utf-8")
    def L(s):
        s = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"; print(s, flush=True); log.write(s + "\n"); log.flush()
    L(f"start procs={a.procs} mloc={a.mloc} au_static={a.au_static}")
    if a.smoke:
        v, m = items[len(items) // 2]
        rc, dt, tail = run_one(exe, cwd, v, out, a.mloc, a.au_static)
        csv = os.path.join(out, m["rec"] + ".csv")
        L(f"SMOKE {m['rec']} rc={rc} {dt:.1f}s exists={os.path.exists(csv)}")
        if not os.path.exists(csv):
            L("SMOKE FAILED. OpenFace output:\n" + tail); sys.exit(1)
        L("SMOKE CSV: " + str(check_csv(csv)))
        L("If valid_frac is high (>0.9), conf_mean >0.8 and fps ~29.97 -> run again WITHOUT --smoke."); return
    todo = [(v, m) for v, m in items if not (os.path.exists(os.path.join(out, m["rec"] + ".csv")) and os.path.getsize(os.path.join(out, m["rec"] + ".csv")) > 200)]
    L(f"{len(todo)} to run ({len(items)-len(todo)} cached)")
    t0, done, fail = time.time(), 0, []
    with ThreadPoolExecutor(a.procs) as ex:
        futs = {ex.submit(run_one, exe, cwd, v, out, a.mloc, a.au_static): m for v, m in todo}
        for f in as_completed(futs):
            m = futs[f]; rc, dt, tail = f.result(); done += 1
            if rc != 0 or not os.path.exists(os.path.join(out, m["rec"] + ".csv")):
                fail.append(m["rec"]); L(f"FAIL {m['rec']} rc={rc} {tail[-200:]!r}")
            if done % 25 == 0:
                el = time.time() - t0; L(f"{done}/{len(todo)} done, {el/60:.1f} min elapsed, ETA {(len(todo)-done)*el/done/60:.1f} min, failures {len(fail)}")
    L(f"FINISHED {done} run, {len(fail)} failed: {fail[:10]}")


if __name__ == "__main__":
    main()
