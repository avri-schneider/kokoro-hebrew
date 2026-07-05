#!/usr/bin/env python3
"""
test_inference_hebrew.py — Synthesize Hebrew speech from a fine-tuned Kokoro model.

Kokoro/misaki have NO Hebrew lang_code, so we bypass KPipeline's G2P entirely:
we phonemize with hebrew_g2p.phonemize_hebrew (the SAME espeak-'he' path used in
training) and feed the phoneme string straight into KModel.forward, indexing the
voicepack at pack[len(phonemes)-1] exactly like KPipeline.infer does.

Usage (from WSL, inside venv):
    # From a StyleTTS2 stage-2 checkpoint (auto-converted to Kokoro format):
    python test_inference_hebrew.py \
        --checkpoint ~/kokoro-82-heb-run/logs/kokoro-hebrew/epoch_2nd_00019.pth \
        --voicepack  ~/kokoro-82-heb-run/voices/he_shaul.pt \
        --output-dir ~/kokoro-82-heb-run/test_output

    # Synthesize your own (VOCALIZED / niqqud) text:
    python test_inference_hebrew.py --checkpoint ... --voicepack ... \
        --text "שָׁלוֹם, מָה שְׁלוֹמְךָ הַיּוֹם?"
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

HEB_DIR = Path(__file__).resolve().parent
REPO = Path("/mnt/c/Users/avris/kokoro-82-heb/recipe")
STYLE = REPO / "StyleTTS2"
os.environ.setdefault("STYLETTS2_DIR", str(STYLE))
sys.path.insert(0, str(HEB_DIR))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "kokoro"))  # prefer the submodule kokoro

from hebrew_g2p import phonemize_hebrew  # noqa: E402

# Vocalized (niqqud) Hebrew test sentences — swap freely with --text.
DEFAULT_SENTENCES = [
    "שָׁלוֹם, מָה שְׁלוֹמְךָ הַיּוֹם?",
    "הַיּוֹם מֶזֶג הָאֲוִיר נָעִים וְשָׁמֵשׁ זוֹרַחַת.",
    "אֲנִי אוֹהֵב לִלְמוֹד שָׂפוֹת חֲדָשׁוֹת.",
    "כַּמָּה עוֹלֶה כַּרְטִיס לָרַכֶּבֶת לְתֵל אָבִיב?",
    "תּוֹדָה רַבָּה עַל כָּל הָעֶזְרָה שֶׁלְּךָ.",
]

NIQQUD_RE = re.compile(r"[֑-ׇ]")
SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_for_synthesis(text: str, max_phon: int = 500):
    """Split text into chunks whose phoneme length stays under the voicepack cap (510)."""
    chunks, cur = [], ""
    for sent in SPLIT_RE.split(text.strip()):
        if not sent:
            continue
        cand = (cur + " " + sent).strip() if cur else sent
        ph, _ = phonemize_hebrew(cand)
        if len(ph) >= max_phon and cur:
            chunks.append(cur)
            cur = sent
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="StyleTTS2 stage-2 .pth (auto-converted)")
    g.add_argument("--model", help="Already-converted Kokoro-format .pth")
    ap.add_argument("--voicepack", required=True, help="Voicepack .pt (extract_voicepack.py)")
    ap.add_argument("--config", default=os.path.expanduser("~/kokoro-82-heb-run/training/config.json"))
    ap.add_argument("--output-dir", default=os.path.expanduser("~/kokoro-82-heb-run/test_output"))
    ap.add_argument("--text", default=None, help="Synthesize this (VOCALIZED) text instead of the default set")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    import torch
    import numpy as np
    import soundfile as sf
    from kokoro import KModel

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    # Resolve model: convert a training checkpoint if needed.
    if args.checkpoint:
        from test_inference import convert_checkpoint
        out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
        model_path = convert_checkpoint(args.checkpoint, str(out / "kokoro_hebrew_converted.pth"))
    else:
        model_path = args.model

    print(f"Loading KModel (device={device})")
    kmodel = KModel(repo_id="hexgrad/Kokoro-82M", config=args.config, model=model_path).to(device).eval()

    voice = torch.load(args.voicepack, map_location=device, weights_only=True)
    # Normalize voicepack to [N,1,256] for pack[len-1] indexing.
    if voice.dim() == 1:        # [256]
        voice = voice.view(1, 1, -1).expand(510, 1, voice.shape[-1]).clone()
    elif voice.dim() == 2:      # [1,256] or [N,256]
        voice = voice.unsqueeze(1) if voice.shape[0] != 1 else voice.unsqueeze(0).expand(510, 1, voice.shape[-1]).clone()

    sentences = [args.text] if args.text else DEFAULT_SENTENCES
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(sentences, 1):
        if not NIQQUD_RE.search(text):
            print(f"[{i}] WARNING: text has no niqqud — vowels will be wrong: {text}")
        pieces = []
        for chunk in split_for_synthesis(text):
            ps, dropped = phonemize_hebrew(chunk)
            if dropped:
                print(f"    dropped OOV chars: {dict(dropped)}")
            if not ps:
                continue
            n = min(len(ps), voice.shape[0]) - 1
            ref_s = voice[n]
            with torch.no_grad():
                output = kmodel(ps, ref_s, args.speed, return_output=True)
            pieces.append(output.audio.cpu().numpy())
            print(f"[{i}] '{chunk[:40]}...'  phonemes[{len(ps)}]: {ps[:50]}...")
        if pieces:
            audio = np.concatenate(pieces)
            wav = out / f"he_test_{i:02d}.wav"
            sf.write(str(wav), audio, 24000)
            print(f"    saved {wav} ({len(audio)/24000:.1f}s)")
        else:
            print(f"[{i}] no audio produced")

    print(f"\nDone. Audio in {out}")


if __name__ == "__main__":
    main()
