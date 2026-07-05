# Kokoro-82M — Hebrew Fine-Tuning

Fine-tune [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) for **Hebrew**
using the community StyleTTS2 training recipe
([semidark/kikiri-tts](https://github.com/semidark/kikiri-tts)) — Kokoro's
official training code was never released, and this patched-StyleTTS2 recipe is
the proven path for adding a *new language*.

Target voice: **SASPEECH** gold-standard (Shaul Amsterdamski, single speaker,
already vocalized with niqqud).

> **Reading this in the `kokoro-hebrew` repo?** These scripts live in `training/`
> here (the walkthrough below calls the folder `hebrew/` — same files). The
> patched-StyleTTS2 **recipe is a separate dependency**: clone it yourself with
> `git clone https://github.com/semidark/kikiri-tts recipe` (it pulls the
> StyleTTS2 + kokoro submodules). Paths like `C:\Users\avris\...` and
> `~/kokoro-82-heb-run/` below are the author's original environment — substitute
> your own. The dataset is **not** included: see [`../DATASET.md`](../DATASET.md).

---

## Layout (deliberate, for performance)

| Where | Path | Why |
|-------|------|-----|
| Code / configs (this repo) | `C:\Users\avris\kokoro-82-heb\` (`/mnt/c/...`) | Windows-editable. Read-mostly during training. |
| Upstream recipe clone | `…\recipe\` (`StyleTTS2/`, `kokoro/`) | Patched StyleTTS2 + utility models. |
| venv + audio + checkpoints | `~/kokoro-82-heb-run/` (WSL-native) | `/mnt/c` is ~10× slower for the per-step dataloader and 300 MB checkpoint writes. |

> Everything runs **inside WSL** (Ubuntu 24.04). Browse the WSL run dir from
> Windows at `\\wsl.localhost\Ubuntu\home\avris\kokoro-82-heb-run`.

`hebrew/` files:
- `setup_wsl.sh` — one-time env setup (uv venv + deps; **no sudo**)
- `hebrew_g2p.py` — Hebrew → Kokoro-vocab phonemizer (shared by train + inference)
- `prepare_hebrew.py` — SASPEECH → 24 kHz wavs + phonemized train/val/OOD lists
- `config_hebrew_ft.yml` — training config (tuned for 16 GB VRAM)
- `smoke_test.py` — fast pre-flight checks
- `run_training.sh` — driver: `prepare | weights | smoke | stage1 | stage2 | all`
- `test_inference_hebrew.py` — synthesize Hebrew from a checkpoint

---

## Quickstart (run from a WSL shell)

```bash
cd /mnt/c/Users/avris/kokoro-82-heb/hebrew

# 1) One-time environment (uv venv + torch/cu124 + StyleTTS2 deps + espeak via pip)
bash setup_wsl.sh

# 2) Build the dataset (resample + phonemize + split)
bash run_training.sh prepare

# 3) Download + convert Kokoro-82M base weights
bash run_training.sh weights

# 4) Pre-flight checks (phonemes in-vocab, wavs present, weights load, CUDA)
bash run_training.sh smoke

# 5) Stage 1 (acoustic + alignment).  Watch first-step losses (see table below),
#    Ctrl+C once they look healthy if you only want a smoke run.
bash run_training.sh stage1

# 6) Stage 2 (prosody + SLM adversarial)
bash run_training.sh stage2

# 7) Extract a voicepack from the trained model
source ~/kokoro-82-heb-run/venv/bin/activate
python ../recipe/scripts/extract_voicepack.py \
    --model ~/kokoro-82-heb-run/logs/kokoro-hebrew/epoch_2nd_00019.pth \
    --audio-dir ~/kokoro-82-heb-run/dataset/audio \
    --output ~/kokoro-82-heb-run/voices/he_shaul.pt

# 8) Synthesize Hebrew test sentences
python test_inference_hebrew.py \
    --checkpoint ~/kokoro-82-heb-run/logs/kokoro-hebrew/epoch_2nd_00019.pth \
    --voicepack  ~/kokoro-82-heb-run/voices/he_shaul.pt
```

---

## How Hebrew is handled (the make-or-break part)

Hebrew is an *abjad* — written without vowels — so phonemization is the crux.
We use **[phonikud](https://github.com/thewh1teagle/phonikud)**, a rule-based FST
that converts **vocalized** (niqqud) Hebrew directly to IPA. SASPEECH transcripts
are already vocalized (via Nakdimon), so phonikud keeps the vowel information:

```
שָׁלוֹם, צְלִיל אַבְרָהָם.   ->   ʃalˈom, tslˈil ʔavʁahˈam.
```

`hebrew_g2p.py` then runs `normalize_to_kokoro()` to confine the IPA to Kokoro's
fixed **178-token vocabulary**. phonikud's inventory (a e i o u; b v d h z χ t j k
l m n s f p ts tʃ w ʔ ɡ ʁ ʃ ʒ dʒ; stress ˈ) maps cleanly — **zero** characters
were dropped on the SASPEECH set.

> **Why not espeak-ng?** Its Hebrew voice mis-handles niqqud (it falls back to
> English and spells out letter-names), and without niqqud it drops vowels. It
> throws away exactly the information this dataset provides. phonikud is the
> correct tool.

- `TextCleaner` **silently drops** any out-of-vocab character, so `prepare_hebrew.py`
  and `smoke_test.py` both report dropped characters. If one ever appears, add it
  to `_FIXUPS` in `hebrew_g2p.py`.
- The **same** phonemizer is used at inference, so train/inference phonemes match.
- To synthesize *your own* text it must be **vocalized**. Unvocalized Hebrew can be
  auto-diacritized first with [Dicta Nakdan](https://nakdan.dicta.org.il/),
  [Nakdimon](https://github.com/elazarg/nakdimon), or phonikud's own ONNX niqqud
  model (`pip install phonikud-onnx`).

---

## Expectations & caveats

- **Data size:** SASPEECH gold standard is **~4 h**. The recipe recommends **20 h+**
  (50 h ideal) for a brand-new language. 4 h gives a real proof-of-concept; expect
  artifacts. To improve, augment with the larger **SASPEECH automatic** subset
  (~25–30 h, machine-transcribed + auto-niqqud) — drop it into the same pipeline.
- **PL-BERT is English.** The recipe reuses the English phoneme-BERT; it still
  helps via shared IPA, but it is not Hebrew-aware. This is a known limitation.
- **Time:** Validated at ~1.7 steps/s → **≈14 min/epoch** (1441 steps), so
  Stage 1 (20 ep) ≈ 4–5 h; Stage 2 is slower. ~1 day total. Tune
  `epochs_1st`/`epochs_2nd`.
- **Validated:** Stage 1 runs with finite, healthy losses (Mel ~0.41 from step 1,
  confirming the pretrained Kokoro weights + symbol mapping loaded correctly).

### Healthy first-step losses (stage 1)
| Loss | Range | | Loss | Range |
|------|-------|-|------|-------|
| Mel  | 0.8–1.5 (drops fast) | | Mono | 0.01–0.1 |
| Gen  | 3–6 | | S2S | 1–6 |
| Disc | 4–6 | | | |

A **NaN mel loss** almost always means a phoneme/symbol-mapping problem.
**Stage 2** mel loss should *start* ~0.43 (weights loaded right), not ~7.5 (random init).

### VRAM (16 GB) — validated settings
`config_hebrew_ft.yml` uses **`batch_size: 2`, `max_len: 160`** → ~9.5 GB used in
Stage 1 (batch_size 4 OOMs on the generator backward). There's headroom to try
`batch_size: 3` for Stage-1-only speed, but 2 is the safe default that also fits
the heavier Stage 2 (WavLM adversarial). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
is exported by `run_training.sh`.

### WSL gotcha: `num_workers: 0`
The config sets `num_workers: 0`. In WSL2, DataLoader worker processes are forked
*after* CUDA is initialized, which corrupts the CUDA context
(`CUDA driver error: unknown error`). Keep it at 0 here.

### If training errors on `transformers`
This env may install `transformers` 5.x. StyleTTS2's PL-BERT/WavLM loaders and
kokoro target 4.x. If you hit import/loading errors, pin:
```bash
source ~/kokoro-82-heb-run/venv/bin/activate
uv pip install "transformers>=4.44,<5"
```
