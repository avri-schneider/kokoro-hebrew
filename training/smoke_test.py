#!/usr/bin/env python3
"""
smoke_test.py — Pre-flight checks before long Kokoro Hebrew training runs.

Catches the Hebrew-specific failure modes cheaply (seconds, no GPU loop):
  1. Phonemizer works and produces in-vocab phonemes.
  2. train/val lists reference existing 24 kHz mono wavs.
  3. Every phoneme char in the lists is in Kokoro's 178-token vocab
     (TextCleaner silently DROPS unknown chars, so we must verify here).
  4. Converted base weights exist and contain the 5 Kokoro components.
  5. Utility models (ASR/JDC/PLBERT) and CUDA are present.

The remaining guide step — "forward+backward, 2 steps, losses finite" — is best
done by briefly launching the real trainer:
    bash run_training.sh stage1     # watch first-step losses, Ctrl+C if healthy
"""
from __future__ import annotations

import argparse
import os
import sys
import wave
from collections import Counter
from pathlib import Path

import yaml

HEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HEB_DIR))
REPO = Path("/mnt/c/Users/avris/kokoro-82-heb/recipe")
STYLE = REPO / "StyleTTS2"
os.environ.setdefault("STYLETTS2_DIR", str(STYLE))
sys.path.insert(0, str(STYLE))

from hebrew_g2p import phonemize_hebrew  # noqa: E402
from kokoro_symbols import dicts as KOKORO_DICTS, symbols  # noqa: E402

OK = "✅"
BAD = "❌"
fail = 0


def check(cond, msg_ok, msg_bad):
    global fail
    if cond:
        print(f"  {OK} {msg_ok}")
    else:
        print(f"  {BAD} {msg_bad}")
        fail += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HEB_DIR / "config_hebrew_ft.yml"))
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    dp = cfg["data_params"]
    root = Path(dp["root_path"])
    train_list = Path(dp["train_data"])
    val_list = Path(dp["val_data"])

    print(f"\n[1] Symbol vocab")
    check(len(symbols) == 178, f"vocab is 178 tokens", f"vocab is {len(symbols)} (expected 178)")

    print(f"\n[2] Hebrew phonemizer")
    samples = ["שָׁלוֹם, צְלִיל אַבְרָהָם.", "הָאָרֶץ יָפָה מְאוֹד הַיּוֹם.",
               "לְגַמְרֵי, מַדְהִים, לֹא?"]
    agg = Counter()
    for s in samples:
        ph, dropped = phonemize_hebrew(s)
        agg.update(dropped)
        print(f"     {s}\n       -> {ph}")
    check(not agg, "phonemizer output fully in-vocab",
          f"phonemizer dropped chars: {dict(agg)} (add to _FIXUPS in hebrew_g2p.py)")

    print(f"\n[3] Train/val lists + audio")
    for lst, name in [(train_list, "train"), (val_list, "val")]:
        if not lst.exists():
            check(False, "", f"{name}_list missing: {lst}")
            continue
        lines = [l.rstrip("\n") for l in open(lst, encoding="utf-8") if l.strip()]
        oov = Counter()
        missing = 0
        bad_audio = 0
        checked_audio = 0
        for i, line in enumerate(lines):
            parts = line.split("|")
            if len(parts) != 3:
                continue
            fn, ipa, _spk = parts
            for ch in ipa:
                if ch not in KOKORO_DICTS:
                    oov[ch] += 1
            wav = root / fn
            if not wav.exists():
                missing += 1
            elif i < 25:  # spot-check audio specs on first 25
                checked_audio += 1
                try:
                    w = wave.open(str(wav), "rb")
                    if w.getframerate() != 24000 or w.getnchannels() != 1:
                        bad_audio += 1
                    w.close()
                except Exception:
                    bad_audio += 1
        print(f"     {name}: {len(lines)} lines")
        check(missing == 0, f"{name}: all wavs present", f"{name}: {missing} wavs missing under {root}")
        check(not oov, f"{name}: all phonemes in-vocab",
              f"{name}: OOV phoneme chars {dict(oov)} (these get silently dropped!)")
        check(bad_audio == 0, f"{name}: audio is 24kHz mono ({checked_audio} checked)",
              f"{name}: {bad_audio} clips not 24kHz mono")

    print(f"\n[4] Base weights")
    wpath = Path(cfg["pretrained_model"])
    if wpath.exists():
        import torch
        st = torch.load(str(wpath), map_location="cpu", weights_only=True)
        net = st.get("net", {})
        need = ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]
        have = [k for k in need if k in net]
        check(set(need) <= set(net.keys()),
              f"weights contain {have}", f"weights missing {set(need)-set(net.keys())}")
    else:
        check(False, "", f"base weights not found: {wpath} (run: run_training.sh weights)")

    print(f"\n[5] Utility models + CUDA")
    for rel in ["Utils/ASR/epoch_00080.pth", "Utils/JDC/bst.t7", "Utils/PLBERT/step_1000000.t7"]:
        p = STYLE / rel
        check(p.exists(), f"{rel}", f"missing {rel}")
    try:
        import torch
        check(torch.cuda.is_available(),
              f"CUDA: {torch.cuda.get_device_name(0)}", "CUDA not available")
    except Exception as e:
        check(False, "", f"torch/CUDA error: {e}")

    print("\n" + "=" * 60)
    if fail:
        print(f"{BAD} {fail} check(s) FAILED — fix before training.")
        sys.exit(1)
    print(f"{OK} All pre-flight checks passed. Next: bash run_training.sh stage1")


if __name__ == "__main__":
    main()
