#!/usr/bin/env python3
"""
speaker_similarity.py — Does the synthesized voice sound like the REAL Shaul,
and does it get MORE similar as training progresses?
=============================================================================
Metric = cosine similarity between speaker-verification embeddings of generated
audio and real Shaul reference audio. This is the "SIM" metric used to evaluate
zero-shot / fine-tuned TTS (VALL-E, XTTS, etc.). It is BLIND to *what* is said
(that's WER's job) and measures only *who* it sounds like — the complement WER
can't see.

Embedder: SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb), the field-
standard speaker-verification net (~0.8% EER on VoxCeleb). CPU by default so it
never contends with GPU training.

Calibration (what makes a raw cosine number meaningful):
  ceiling = real-Shaul vs real-Shaul centroid (held-out)  -> the target
  floor   = ECAPA cross-speaker cosine (empirically ~0.05) -> "not him"
  progress% = (sim - floor) / (ceiling - floor)            -> 0=stranger, 1=Shaul

Usage:
  # score one checkpoint's samples against a real-Shaul reference:
  python speaker_similarity.py --ref-dir <real wavs> --gen-dir <he_test_*.wav dir>

  # score a whole training progression (many checkpoint sample dirs):
  python speaker_similarity.py --ref-dir <real wavs> --progression <dir1> <dir2> ...
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

TARGET_SR = 16000
# Empirical ECAPA cross-speaker cosine (VoxCeleb impostor mean). A different
# speaker sits near here; used only as the calibration floor.
DEFAULT_FLOOR = 0.05

_encoder = None


def _get_encoder(device: str = "cpu"):
    global _encoder
    if _encoder is None:
        from speechbrain.inference.speaker import EncoderClassifier
        savedir = os.path.expanduser("~/kokoro-82-heb-run/models/ecapa")
        _encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir,
            run_opts={"device": device},
        )
    return _encoder


def _load_16k_mono(path: str) -> np.ndarray:
    import soundfile as sf
    import librosa
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype("float32")
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    return y


def embed_file(path: str, device: str = "cpu") -> np.ndarray | None:
    """L2-normalized ECAPA embedding for one wav, or None if audio is unusable."""
    import torch
    y = _load_16k_mono(path)
    if len(y) < TARGET_SR // 4:        # < 0.25 s: too short to be meaningful
        return None
    if not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-4:
        return None                    # NaN or silence -> no valid embedding
    enc = _get_encoder(device)
    with torch.no_grad():
        emb = enc.encode_batch(torch.from_numpy(y).unsqueeze(0)).squeeze().cpu().numpy()
    n = np.linalg.norm(emb)
    return emb / n if n > 0 else None


def embed_dir(pattern_dir: str, glob_pat: str = "*.wav", device: str = "cpu"):
    embs = []
    for w in sorted(glob.glob(os.path.join(pattern_dir, glob_pat))):
        e = embed_file(w, device)
        if e is not None:
            embs.append(e)
    return embs


def reference_centroid(ref_dir: str, n: int = 80, seed: int = 0,
                       glob_pat: str = "*.wav", device: str = "cpu"):
    """Sample n real-Shaul clips -> (centroid, ceiling_mean, ceiling_std).

    ceiling = mean cosine of each sampled clip vs the centroid of the OTHERS
    (leave-one-out), i.e. how similar real Shaul is to himself — the target the
    TTS should approach.
    """
    wavs = sorted(glob.glob(os.path.join(ref_dir, glob_pat)))
    if not wavs:
        sys.exit(f"no reference wavs in {ref_dir}")
    rng = np.random.default_rng(seed)
    if len(wavs) > n:
        wavs = list(rng.choice(wavs, size=n, replace=False))
    embs = [e for e in (embed_file(w, device) for w in wavs) if e is not None]
    E = np.stack(embs)
    centroid = E.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    # leave-one-out same-speaker similarity
    loo = []
    for i in range(len(E)):
        c = np.delete(E, i, axis=0).mean(axis=0)
        c /= np.linalg.norm(c)
        loo.append(float(E[i] @ c))
    loo = np.array(loo)
    return centroid, float(loo.mean()), float(loo.std())


def score_dir(gen_dir: str, centroid: np.ndarray, glob_pat: str = "he_test_*.wav",
              device: str = "cpu"):
    """Mean cosine sim of generated clips in gen_dir vs the reference centroid."""
    embs = embed_dir(gen_dir, glob_pat, device)
    if not embs:
        # fall back to any wav if the he_test_ naming isn't used
        embs = embed_dir(gen_dir, "*.wav", device)
    if not embs:
        return None
    sims = np.array([float(e @ centroid) for e in embs])
    return float(sims.mean()), float(sims.std()), len(sims)


def progress_pct(sim: float, ceiling: float, floor: float = DEFAULT_FLOOR) -> float:
    denom = max(1e-6, ceiling - floor)
    return max(0.0, min(1.0, (sim - floor) / denom)) * 100.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-dir", required=True, help="dir of REAL Shaul wavs")
    ap.add_argument("--gen-dir", help="dir of generated he_test_*.wav (one checkpoint)")
    ap.add_argument("--progression", nargs="+",
                    help="multiple checkpoint sample dirs, scored in order")
    ap.add_argument("--n-ref", type=int, default=80)
    ap.add_argument("--ref-glob", default="*.wav")
    ap.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--csv", help="append progression rows to this CSV")
    args = ap.parse_args()

    print(f"Building real-Shaul reference from up to {args.n_ref} clips in {args.ref_dir} ...")
    centroid, ceil_m, ceil_s = reference_centroid(
        args.ref_dir, n=args.n_ref, glob_pat=args.ref_glob, device=args.device)
    print(f"  ceiling (real-vs-real): {ceil_m:.3f} ± {ceil_s:.3f}   floor: {args.floor:.3f}")

    dirs = args.progression or ([args.gen_dir] if args.gen_dir else [])
    if not dirs:
        sys.exit("give --gen-dir or --progression")

    print(f"\n{'checkpoint':<28} {'sim':>7} {'±':>6} {'n':>3}  {'progress→Shaul':>14}")
    print("-" * 66)
    rows = []
    for d in dirs:
        r = score_dir(d, centroid, device=args.device)
        name = os.path.basename(os.path.normpath(d))
        if r is None:
            print(f"{name:<28} {'—  no usable audio':>7}")
            continue
        sim, std, k = r
        pct = progress_pct(sim, ceil_m, args.floor)
        bar = "█" * int(pct / 5)
        print(f"{name:<28} {sim:>7.3f} {std:>6.3f} {k:>3}  {pct:>6.1f}%  {bar}")
        rows.append((name, sim, std, k, pct))

    if len(rows) >= 2:
        first, last = rows[0][1], rows[-1][1]
        trend = "↑ improving" if last > first else ("↓ regressing" if last < first else "flat")
        print("-" * 66)
        print(f"trend first→last: {first:.3f} → {last:.3f}  ({trend}); "
              f"ceiling {ceil_m:.3f}")

    if args.csv and rows:
        import csv as _csv
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = _csv.writer(f)
            if new:
                w.writerow(["checkpoint", "speaker_sim", "std", "n",
                            "progress_pct", "ceiling", "floor"])
            for name, sim, std, k, pct in rows:
                w.writerow([name, f"{sim:.4f}", f"{std:.4f}", k,
                            f"{pct:.1f}", f"{ceil_m:.4f}", f"{args.floor}"])
        print(f"\nwrote {len(rows)} rows -> {args.csv}")


if __name__ == "__main__":
    main()
