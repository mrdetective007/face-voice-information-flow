#!/usr/bin/env python3
"""Environment verification. Run inside the .venv:  python code/setup_check.py
Prints PASS/FAIL per item with the exact fix, and writes results/setup_check.txt."""
import glob, importlib, os, shutil, subprocess, sys, platform
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
lines = []
def rep(ok, name, detail="", fix=""):
    s = f"[{'PASS' if ok else 'FAIL'}] {name} {detail}" + (f"\n        FIX: {fix}" if (fix and not ok) else ""); print(s); lines.append(s); return ok
rep(True, "python", f"{sys.version.split()[0]} on {platform.platform()}; cpu cores = {os.cpu_count()}")
for mod, pipname in [("numpy","numpy"),("scipy","scipy"),("pandas","pandas"),("librosa","librosa"),("soundfile","soundfile"),("matplotlib","matplotlib"),("jpype","jpype1")]:
    try: m = importlib.import_module(mod); rep(True, mod, getattr(m, "__version__", ""))
    except Exception as e: rep(False, mod, f"({type(e).__name__})", f"pip install {pipname}")
rep(shutil.which("ffmpeg") is not None, "ffmpeg on PATH", shutil.which("ffmpeg") or "", "add ffmpeg\\bin to PATH and reopen the terminal")
try:
    out = subprocess.run(["java", "-version"], capture_output=True, text=True); rep(out.returncode == 0, "java", (out.stderr or out.stdout).splitlines()[0] if (out.stderr or out.stdout) else "", "install a JDK/JRE (Temurin 17 or 21) and add to PATH; JPype needs it")
except Exception: rep(False, "java", "not found", "install Temurin JDK 21 from adoptium.net, tick 'Add to PATH' and 'Set JAVA_HOME'")
jar = [p for p in (os.environ.get("JIDT_JAR",""), os.path.join(ROOT,"lib","infodynamics.jar"), os.path.join(ROOT,"infodynamics.jar")) if p and os.path.isfile(p)]
rep(bool(jar), "infodynamics.jar", jar[0] if jar else "", f"copy infodynamics.jar into {os.path.join(ROOT,'lib')}")
if jar:
    try:
        sys.path.insert(0, HERE); import jidt_wrap as J, numpy as np
        rng = np.random.default_rng(0); x = rng.standard_normal(2000); y = 0.6*x + 0.8*rng.standard_normal(2000)
        v = J.mi([(x.reshape(-1,1), y.reshape(-1,1))], k=4); rep(abs(v - (-0.5*np.log(1-0.36))) < 0.04, "JIDT KSG self-test", f"MI={v:.3f} nats (analytic 0.223)")
    except Exception as e: rep(False, "JIDT via JPype", f"{type(e).__name__}: {e}", "pip install jpype1 ; ensure JAVA_HOME is set")
of = glob.glob(os.path.join(ROOT, "OpenFace*", "FeatureExtraction.exe"))
rep(bool(of), "OpenFace FeatureExtraction.exe", of[0] if of else "", "unzip OpenFace_2.2.0_win_x64.zip into the project folder")
if of:
    pe = os.path.join(os.path.dirname(of[0]), "model", "patch_experts")
    cen = glob.glob(os.path.join(pe, "cen_patches_*_of.dat"))
    rep(len(cen) == 4, "OpenFace CEN patch experts (default model)", f"{len(cen)}/4 found", "in PowerShell: cd OpenFace_2.2.0_win_x64 ; .\\download_models.ps1   (if the links are dead, use --mloc model/main_clnf_general.txt, a documented deviation)")
ds = glob.glob(os.path.join(ROOT, "dataset", "**", "01-01-*.mp4"), recursive=True)
rep(len(ds) == 1440, "RAVDESS AV-speech clips", f"{len(ds)} found (expect 1440)", "check dataset folder")
open(os.path.join(ROOT, "results", "setup_check.txt"), "w", encoding="utf-8").write("\n".join(lines)) if os.path.isdir(os.path.join(ROOT, "results")) else None
print("\nAll PASS -> go to RUN_ME.md step 2." if all(l.startswith("[PASS]") for l in lines) else "\nFix the FAIL items above, re-run this script, then paste its output to me.")
