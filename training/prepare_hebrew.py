#!/usr/bin/env python3
"""
prepare_hebrew.py — Build StyleTTS2 training data from SASPEECH (Hebrew)
=======================================================================
Handles BOTH SASPEECH subsets (OpenSLR 134):

  GOLD  (saspeech_gold_standard, ~4h): LJSpeech layout, whole-file wavs,
        metadata `id|text|text`, human niqqud. One utterance per wav.

  AUTO  (saspeech_automatic_data, ~26h): metadata
        `utt_id|file_id|start|end|transcription|source_file_id`, niqqud added
        at release by Nakdimon. One source wav `wavs/<file_id>.wav` may hold
        MANY utterances → we SLICE each by [start,end]. Noisier
        (Whisper-transcribed); use for stage-1 breadth, then fine-tune stage-2
        on gold.

Outputs (under <run>/dataset{tag}/ and <run>/training{tag}/):
  audio/<id>.wav     resampled to 24 kHz mono 16-bit PCM (sliced for AUTO)
  metadata.csv       filename|text|speaker
  phonemes.csv       filename|ipa
  train_list.txt     filename|ipa|speaker
  val_list.txt       filename|ipa|speaker
  OOD_texts.txt      held-out Hebrew phoneme strings (SLM adversarial)

Phonemization uses hebrew_g2p.phonemize_hebrew (phonikud -> Kokoro vocab), the
same function used at inference. For AUTO, rows that arrive unvocalized are
diacritized first via restore_niqqud (phonikud ONNX); see --restore-niqqud.

Usage (from WSL, inside the venv):
    # gold (unchanged):
    python prepare_hebrew.py --src /mnt/c/Users/avris/saspeech_gold_standard

    # automatic (stage-1 breadth), separate output dirs:
    python prepare_hebrew.py \
        --src ~/saspeech_automatic_dl/saspeech_automatic_data \
        --format auto --out-tag _auto --restore-niqqud missing
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Make sibling modules importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hebrew_g2p import phonemize_hebrew, VALID_SYMBOLS  # noqa: E402

SAMPLE_RATE = 24000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="/mnt/c/Users/avris/saspeech_gold_standard",
                   help="SASPEECH dataset dir (contains metadata.csv + wavs/)")
    p.add_argument("--run-dir", default=os.path.expanduser("~/kokoro-82-heb-run"),
                   help="WSL-native run dir (output)")
    p.add_argument("--format", choices=["gold", "auto", "detect"], default="detect",
                   help="Metadata format. 'detect' inspects column count (default).")
    p.add_argument("--out-tag", default="",
                   help="Suffix for output dirs: dataset<tag>/ and training<tag>/ "
                        "(e.g. '_auto' to keep the automatic set beside gold).")
    p.add_argument("--restore-niqqud", choices=["off", "missing", "force"],
                   default="missing",
                   help="AUTO only: neural diacritics policy for rows that need it "
                        "(default 'missing' = restore only unvocalized rows).")
    p.add_argument("--phonikud-model", default=None,
                   help="Path to phonikud ONNX model (else PHONIKUD_MODEL / default).")
    p.add_argument("--speaker", default="he_shaul", help="Human speaker label (metadata.csv only)")
    p.add_argument("--speaker-id", default="0",
                   help="Numeric speaker id for the StyleTTS2 lists (int() is called on it)")
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--min-dur", type=float, default=1.0, help="Min clip seconds")
    p.add_argument("--max-dur", type=float, default=20.0, help="Max clip seconds")
    p.add_argument("--min-phon-len", type=int, default=10,
                   help="Skip utterances whose phoneme string is shorter than this")
    p.add_argument("--max-drop-ratio", type=float, default=0.05,
                   help="Skip utterance if >this fraction of phoneme chars were OOV")
    p.add_argument("--ood-count", type=int, default=300,
                   help="Number of held-out phoneme lines for OOD_texts.txt")
    p.add_argument("--limit", type=int, default=0,
                   help="Process only first N rows (0 = all; for quick smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-resample", action="store_true",
                   help="Reuse already-written wavs in the output audio dir")
    return p.parse_args()


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def detect_format(rows_raw: list[list[str]]) -> str:
    """AUTO if any early row has >=5 cols with float start/end (cols 3,4).
    (Scans past the header row, whose start/end aren't numeric.)"""
    for r in rows_raw[:5]:
        if len(r) >= 5 and _is_float(r[3]) and _is_float(r[4]):
            return "auto"
    return "gold"


def load_metadata(meta_in: Path, fmt: str):
    """Return (fmt, entries). Each entry:
       gold: {id, text, file_id=id, start=None, end=None}
       auto: {id, text, file_id, start, end}
    """
    rows_raw = []
    with open(meta_in, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rows_raw.append(line.split("|"))

    if fmt == "detect":
        fmt = detect_format(rows_raw)

    out = []
    for parts in rows_raw:
        if fmt == "auto":
            # Real SLR134 auto header (README's column order is WRONG):
            #   utterance_id|file_id|transcript|start_time|end_time|source_audio|session
            if len(parts) < 5 or not (_is_float(parts[3]) and _is_float(parts[4])):
                continue  # skip header / malformed
            out.append({"id": parts[0].strip(), "file_id": parts[1].strip(),
                        "text": parts[2].strip(),
                        "start": float(parts[3]), "end": float(parts[4])})
        else:
            if len(parts) < 2:
                continue
            fid = parts[0].strip()
            out.append({"id": fid, "file_id": fid, "text": parts[1].strip(),
                        "start": None, "end": None})
    return fmt, out


def main():
    args = parse_args()
    import librosa
    import soundfile as sf
    from tqdm import tqdm

    src = Path(os.path.expanduser(args.src))
    meta_in = src / "metadata.csv"
    wavs_in = src / "wavs"
    if not meta_in.exists():
        sys.exit(f"ERROR: {meta_in} not found")
    if not wavs_in.exists():
        sys.exit(f"ERROR: {wavs_in} not found")

    fmt, rows = load_metadata(meta_in, args.format)
    if args.limit:
        rows = rows[: args.limit]
    print(f"Format: {fmt.upper()} — read {len(rows):,} utterances from {meta_in}")

    # Restoration policy (AUTO only). Import lazily so gold never needs the model.
    restore_fn = None
    if fmt == "auto" and args.restore_niqqud != "off":
        from restore_niqqud import maybe_restore
        restore_fn = lambda t: maybe_restore(  # noqa: E731
            t, mode=args.restore_niqqud, model_path=args.phonikud_model)

    run = Path(os.path.expanduser(args.run_dir))
    ds_dir = run / f"dataset{args.out_tag}"
    train_dir = run / f"training{args.out_tag}"
    audio_out = ds_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    # Group by source file so each source wav is loaded from disk only once
    # (AUTO packs many utterances per file). Gold is 1:1 so groups are singletons.
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_file[r["file_id"]].append(r)

    entries = []
    dropped_all: Counter = Counter()
    n_missing_wav = n_short_audio = n_long_audio = n_short_phon = n_high_drop = 0
    n_restored = n_slice_err = 0
    total_secs = 0.0

    for fid, group in tqdm(by_file.items(), desc="prepare"):
        wav_src = wavs_in / f"{fid}.wav"
        if not wav_src.exists():
            n_missing_wav += len(group)
            continue

        y_full = None  # load lazily; may be reused across a group's slices
        for r in group:
            fname = f"{r['id']}.wav"
            wav_dst = audio_out / fname

            if args.skip_resample and wav_dst.exists():
                y, _ = librosa.load(str(wav_dst), sr=SAMPLE_RATE, mono=True)
            else:
                if y_full is None:
                    try:
                        y_full, _ = librosa.load(str(wav_src), sr=SAMPLE_RATE, mono=True)
                    except Exception as e:
                        print(f"  load error {fid}: {e}", file=sys.stderr)
                        break
                if r["start"] is None:
                    y = y_full
                else:
                    a = int(r["start"] * SAMPLE_RATE)
                    b = int(r["end"] * SAMPLE_RATE)
                    # Whisper end-times often overshoot the wav end (uniform ~2s
                    # windows on a file that ends mid-window) — clamp rather than
                    # drop; the min-dur / min-phon-len filters discard anything
                    # left too short. Only a genuinely invalid span is an error.
                    if b <= a or a < 0 or a >= len(y_full):
                        n_slice_err += 1
                        continue
                    y = y_full[a:min(b, len(y_full))]

            dur = len(y) / SAMPLE_RATE
            if dur < args.min_dur:
                n_short_audio += 1
                continue
            if dur > args.max_dur:
                n_long_audio += 1
                continue

            # ── Niqqud restoration (AUTO), then phonemize (same path as inference)
            text = r["text"]
            if restore_fn is not None:
                try:
                    text, did = restore_fn(text)
                    n_restored += did
                except Exception as e:
                    print(f"  restore error {r['id']}: {e}", file=sys.stderr)

            ipa, dropped = phonemize_hebrew(text)
            # phonikud restoration may inject '|' prefix-boundary hints (consumed
            # by the G2P above). Strip them before the text lands in the '|'-
            # delimited metadata.csv, where they'd forge a phantom field.
            text = text.replace("|", "")
            dropped_all.update(dropped)
            if len(ipa) < args.min_phon_len:
                n_short_phon += 1
                continue
            n_drop = sum(dropped.values())
            if n_drop and n_drop / max(1, len(ipa) + n_drop) > args.max_drop_ratio:
                n_high_drop += 1
                continue

            if not (args.skip_resample and wav_dst.exists()):
                sf.write(str(wav_dst), y, SAMPLE_RATE, subtype="PCM_16")

            total_secs += dur
            entries.append({"filename": fname, "text": text, "ipa": ipa})

    # ── Report ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Kept            : {len(entries):,} clips  ({total_secs/3600:.2f} h)")
    print(f"Missing WAV     : {n_missing_wav}")
    print(f"Slice errors    : {n_slice_err}")
    print(f"Too short audio : {n_short_audio}  (< {args.min_dur}s)")
    print(f"Too long audio  : {n_long_audio}  (> {args.max_dur}s)")
    print(f"Short phonemes  : {n_short_phon}  (< {args.min_phon_len} chars)")
    print(f"High OOV drop   : {n_high_drop}")
    if fmt == "auto":
        print(f"Niqqud restored : {n_restored}  (mode={args.restore_niqqud})")
    if dropped_all:
        pretty = {f"{c!r} U+{ord(c):04X}": n for c, n in dropped_all.most_common()}
        print("OOV chars dropped (refine _FIXUPS in hebrew_g2p.py if large):")
        for k, v in list(pretty.items())[:40]:
            print(f"    {k}: {v}")
    else:
        print("OOV chars dropped: none — every phoneme mapped into Kokoro vocab.")
    print("=" * 60)

    if not entries:
        sys.exit("ERROR: no usable entries produced.")

    # ── Write metadata.csv + phonemes.csv ────────────────────────────────────
    with open(ds_dir / "metadata.csv", "w", encoding="utf-8") as f:
        f.write("filename|text|speaker\n")
        for e in entries:
            f.write(f"{e['filename']}|{e['text']}|{args.speaker}\n")
    with open(ds_dir / "phonemes.csv", "w", encoding="utf-8") as f:
        f.write("filename|ipa\n")
        for e in entries:
            f.write(f"{e['filename']}|{e['ipa']}\n")

    # ── Train/val split ──────────────────────────────────────────────────────
    rng = random.Random(args.seed)
    rng.shuffle(entries)
    n_val = max(1, int(len(entries) * args.val_ratio))
    val, train = entries[:n_val], entries[n_val:]

    def write_list(path, items):
        with open(path, "w", encoding="utf-8") as f:  # meldataset int()s the speaker
            for e in items:
                f.write(f"{e['filename']}|{e['ipa']}|{args.speaker_id}\n")

    write_list(train_dir / "train_list.txt", train)
    write_list(train_dir / "val_list.txt", val)
    print(f"Wrote train_list.txt ({len(train):,})  val_list.txt ({len(val):,})")

    # ── OOD texts for SLM adversarial training ───────────────────────────────
    ood_pool = [e["ipa"] for e in (val + train) if len(e["ipa"]) >= 30]
    rng.shuffle(ood_pool)
    ood = ood_pool[: args.ood_count]
    with open(train_dir / "OOD_texts.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(ood) + "\n")
    print(f"Wrote OOD_texts.txt ({len(ood)} lines)")

    print("\nDataset preparation complete.")
    print(f"  audio : {audio_out}")
    print(f"  lists : {train_dir}")


if __name__ == "__main__":
    main()
