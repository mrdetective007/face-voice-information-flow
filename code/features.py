"""Feature extraction implementing PREREG.md section 2 exactly (audio + OpenFace AUs -> 30 Hz table).

Nothing here touches information theory. Standardisation (per actor) and PCA happen in preprocess.py.
RAVDESS file name: MM-VC-EE-II-SS-RR-AA.mp4  (MM 01=AV, VC 01=speech, EE emotion 01..08, II 01 normal/02 strong,
SS statement 01/02, RR repetition 01/02, AA actor 01..24).
"""
import os
import re
import subprocess
import numpy as np
import pandas as pd

SR = 16000
HOP = 160           # 10 ms
WIN = 400           # 25 ms
NFFT = 512
AU_COLS = ["AU01_r", "AU04_r", "AU06_r", "AU12_r", "AU25_r"]
AUDIO_COLS = ["logF0", "rms_db", "log_centroid", "log_bandwidth", "mfcc1"]
CONF_MIN = 0.80
MAX_GAP = 3         # frames (100 ms) interpolated
MAX_INVALID_FRAC = 0.20
MIN_SPEECH_FRAMES = 40   # PREREG v1.3 (was 60: real RAVDESS utterances are 1.6-2.2 s = 48-66 frames; see audio_qc)
EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}


def parse_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.fullmatch(r"(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)", stem)
    if not m:
        return None
    mod, voc, emo, inten, stat, rep, act = map(int, m.groups())
    return dict(rec=stem, modality=mod, vocal=voc, emotion=emo, emotion_name=EMOTIONS[emo],
                intensity=("normal" if inten == 1 else "strong"), statement=stat, repetition=rep, actor=act)


def load_audio_from_video(path, sr=SR):
    """Audio is taken from the SAME audiovisual file as the video (guarantees synchrony). Needs ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def audio_features_100hz(y, sr=SR):
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=WIN, hop_length=HOP, center=True)[0]
    cen = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=NFFT, hop_length=HOP, win_length=WIN)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=NFFT, hop_length=HOP, win_length=WIN)[0]
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=NFFT, hop_length=HOP, win_length=WIN, n_mels=40)[1]  # 0-based idx 1
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=600, sr=sr, frame_length=1024, hop_length=HOP)
    n = min(len(rms), len(cen), len(bw), len(mf), len(f0))
    return dict(
        logF0=np.where(voiced[:n], np.log2(np.where(np.isfinite(f0[:n]), f0[:n], 1.0)), np.nan),
        rms_db=20 * np.log10(rms[:n] + 1e-8),
        log_centroid=np.log(cen[:n] + 1.0),
        log_bandwidth=np.log(bw[:n] + 1.0),
        mfcc1=mf[:n],
    )


def speech_region_seconds(y, sr=SR, top_db=30, margin=0.1):
    """[first onset - margin, last offset + margin] (PREREG s2.4)."""
    import librosa
    iv = librosa.effects.split(y, top_db=top_db, frame_length=WIN, hop_length=HOP)
    if len(iv) == 0:
        return None
    return max(0.0, iv[0, 0] / sr - margin), iv[-1, 1] / sr + margin


def align_to_video(feat100, t_video):
    """Video frame k covers [t_k-1/60, t_k+1/60). Value = mean of 10 ms audio frames in the interval;
    F0: median of voiced frames, valid only if >=50% of the audio frames are voiced (PREREG s2.1)."""
    n100 = len(next(iter(feat100.values())))
    ta = np.arange(n100) * 0.01
    out = {k: np.full(len(t_video), np.nan) for k in feat100}
    for i, t in enumerate(t_video):
        sel = (ta >= t - 1 / 60) & (ta < t + 1 / 60)
        if not sel.any():
            continue
        for k, v in feat100.items():
            seg = v[sel]
            if k == "logF0":
                ok = np.isfinite(seg)
                if ok.mean() >= 0.5:
                    out[k][i] = np.median(seg[ok])
            else:
                out[k][i] = np.nanmean(seg)
    return out


def fill_short_gaps(x, max_gap=MAX_GAP):
    """Linear interpolation of NaN gaps of length <= max_gap that have valid values on both sides."""
    x = x.copy()
    isn = np.isnan(x)
    i = 0
    n = len(x)
    while i < n:
        if isn[i]:
            j = i
            while j < n and isn[j]:
                j += 1
            if (j - i) <= max_gap and i > 0 and j < n:
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
            i = j
        else:
            i += 1
    return x


def read_openface(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    need = ["timestamp", "confidence", "success"] + AU_COLS
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{csv_path}: missing OpenFace columns {miss}")
    valid = (df["success"] == 1) & (df["confidence"] >= CONF_MIN)
    out = pd.DataFrame({"t": df["timestamp"].values})
    for c in AU_COLS:
        out[c] = np.where(valid.values, df[c].values, np.nan)
    return out


def build_recording(meta, y, of_df):
    """One recording -> DataFrame at 30 Hz restricted to the speech region, with PREREG s2 rules applied.
    Returns (df or None, status_str)."""
    t = of_df["t"].values
    feats = align_to_video(audio_features_100hz(y), t)
    reg = speech_region_seconds(y)
    if reg is None:
        return None, "no_speech"
    df = of_df.copy()
    for k, v in feats.items():
        df[k] = fill_short_gaps(v) if k == "logF0" else v
    for c in AU_COLS:
        df[c] = fill_short_gaps(df[c].values)
    sp = (df["t"].values >= reg[0]) & (df["t"].values <= reg[1])
    df = df[sp].reset_index(drop=True)
    if len(df) < MIN_SPEECH_FRAMES:
        return None, f"too_short({len(df)})"
    bad = df[AU_COLS].isna().any(axis=1).mean()
    if bad > MAX_INVALID_FRAC:
        return None, f"invalid_face({bad:.2f})"
    for k, v in meta.items():
        df[k] = v
    df["frame"] = np.arange(len(df))
    return df, "ok"
