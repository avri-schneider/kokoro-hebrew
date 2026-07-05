#!/usr/bin/env python3
"""
judge_samples.py — Objective quality check for generated Hebrew TTS.

For each WAV:
  * acoustic health: duration, RMS level (dBFS), % silence, clipping, NaN/empty
  * intelligibility: transcribe with Whisper (Hebrew) and compare to the target
    text via niqqud-stripped word error rate (WER).

Whisper runs on CPU (faster-whisper) so it won't disturb GPU training.

Usage:
    python judge_samples.py --dir <folder with he_test_NN.wav> [--model medium]
"""
from __future__ import annotations
import argparse, re, glob, os, sys
from pathlib import Path

# The target sentences these WAVs were synthesized from (must match
# test_inference_hebrew.DEFAULT_SENTENCES order: he_test_01..05).
TARGETS = [
    "שָׁלוֹם, מָה שְׁלוֹמְךָ הַיּוֹם?",
    "הַיּוֹם מֶזֶג הָאֲוִיר נָעִים וְשָׁמֵשׁ זוֹרַחַת.",
    "אֲנִי אוֹהֵב לִלְמוֹד שָׂפוֹת חֲדָשׁוֹת.",
    "כַּמָּה עוֹלֶה כַּרְטִיס לָרַכֶּבֶת לְתֵל אָבִיב?",
    "תּוֹדָה רַבָּה עַל כָּל הָעֶזְרָה שֶׁלְּךָ.",
]
NIQQUD = re.compile(r"[֑-ׇ]")
PUNCT = re.compile(r"[^א-ת ]")  # keep only base Hebrew letters + space


def norm(t: str) -> list[str]:
    t = NIQQUD.sub("", t)
    t = PUNCT.sub(" ", t)
    return t.split()


def wer(ref: list[str], hyp: list[str]) -> float:
    # Levenshtein on word lists
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    d = list(range(m + 1))
    for i in range(1, n + 1):
        prev, d[0] = d[0], i
        for j in range(1, m + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[m] / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default="large-v3", help="faster-whisper model (medium|large-v3)")
    args = ap.parse_args()

    import numpy as np, soundfile as sf
    from faster_whisper import WhisperModel

    print(f"Loading Whisper '{args.model}' (CPU int8)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    wavs = sorted(glob.glob(os.path.join(args.dir, "he_test_*.wav")))
    if not wavs:
        sys.exit(f"no he_test_*.wav in {args.dir}")

    print(f"\n{'='*70}\nJudging {len(wavs)} clips in {args.dir}\n{'='*70}")
    wers = []
    for i, w in enumerate(wavs):
        y, sr = sf.read(w)
        if y.ndim > 1:
            y = y.mean(1)
        dur = len(y) / sr
        rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
        dbfs = 20 * np.log10(rms + 1e-9)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        clip = float(np.mean(np.abs(y) > 0.99))
        sil = float(np.mean(np.abs(y) < 0.01))
        nan = bool(np.any(np.isnan(y)))

        segs, _ = model.transcribe(w, language="he", beam_size=5)
        hyp_text = "".join(s.text for s in segs).strip()

        idx = i if i < len(TARGETS) else -1
        tgt = TARGETS[idx] if idx >= 0 else ""
        e = wer(norm(tgt), norm(hyp_text)) if tgt else float("nan")
        if tgt:
            wers.append(e)

        print(f"\n[{i+1}] {os.path.basename(w)}  ({dur:.1f}s)")
        print(f"    acoustic: {dbfs:5.1f} dBFS | peak {peak:.2f} | clip {clip*100:.1f}% | silence {sil*100:.0f}% | NaN={nan}")
        print(f"    target  : {tgt}")
        print(f"    heard   : {hyp_text}")
        if tgt:
            print(f"    WER     : {e*100:.0f}%  {'✅ intelligible' if e<=0.3 else ('🟡 partial' if e<=0.7 else '❌ poor')}")

    if wers:
        avg = sum(wers) / len(wers)
        print(f"\n{'='*70}")
        print(f"Mean WER: {avg*100:.0f}%  (lower=better; <30% good, 30-70% rough, >70% poor)")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
