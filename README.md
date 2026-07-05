# kokoro-hebrew

Hebrew text-to-speech by fine-tuning [**Kokoro-82M**](https://huggingface.co/hexgrad/Kokoro-82M)
(StyleTTS2 architecture) on the **SASPEECH** dataset — plus the full, reproducible
training pipeline that produced it.

- **Single speaker** (Shaul Amsterdamski), **24 kHz**, vocalized-Hebrew input.
- **~3% word error rate** (Whisper large-v3 round-trip) on the best checkpoint —
  clear, intelligible Hebrew.
- Hebrew G2P via [**phonikud**](https://github.com/thewh1teagle/phonikud); the
  same phonemizer is used at training and inference time.

> 🔊 **Model weights:** [`avris/kokoro-hebrew-saspeech`](https://huggingface.co/avris/kokoro-hebrew-saspeech)
> on Hugging Face (gated, non-commercial). Audio demos are on that model page.
> ⚠️ Weights and dataset are **non-commercial** — see [Licensing](#licensing).

## Repository layout

```
inference/     Standalone Hebrew TTS inference package + weight downloader
training/      The full fine-tuning pipeline (data prep, training, quality loop)
DATASET.md     How to obtain SASPEECH and its (non-commercial) terms
NOTICE         Attribution for bundled / referenced third-party work
THIRD_PARTY_LICENSES.md   Full dependency SBOM + license conformance review
CITATION.cff   How to cite this project and the works it builds on
```

## Quick start — synthesize speech

```bash
cd inference
pip install kokoro phonikud soundfile torch huggingface_hub safetensors

# 1. Accept the terms at https://huggingface.co/avris/kokoro-hebrew-saspeech
# 2. huggingface-cli login
python download_model.py          # fetches + converts the weights into ./

python infer.py --text "שָׁלוֹם, מָה שְׁלוֹמְךָ הַיּוֹם?" --out hello.wav
```
Input must be **vocalized** (niqqud). To vocalize plain Hebrew, use `phonikud-onnx`
(`add_diacritics`) or [Dicta Nakdan](https://nakdan.dicta.org.il/). See
[`inference/README.md`](inference/README.md) for details and the Python API.

On Apple Silicon you can use the safetensors directly with
[`mlx-audio`](https://github.com/Blaizzy/mlx-audio).

## Train your own

The `training/` scripts sit on top of the
[**kikiri-tts**](https://github.com/semidark/kikiri-tts) recipe (a patched
StyleTTS2 + Kokoro fork). High level:

1. **Environment** — `training/setup_wsl.sh` (uv-based, no sudo; built for WSL2).
2. **Data** — download SASPEECH ([`DATASET.md`](DATASET.md)), then
   `training/prepare_hebrew.py` resamples to 24 kHz and phonemizes with phonikud
   (`--format gold|auto|detect`).
3. **Stage 1 / Stage 2** — `training/run_training.sh` drives StyleTTS2 stage-1
   (acoustic/alignment) and stage-2 (prosody + SLM adversarial).
4. **Quality loop** — `training/quality_watcher.py` scores each checkpoint on WER
   (what is said) + ECAPA speaker-similarity (who says it), keeps the best, and
   can roll back on a confirmed regression.
5. **Export** — convert the StyleTTS2 checkpoint to Kokoro's KModel format for
   inference.

See [`training/README.md`](training/README.md) for the full walkthrough and the
hard-won WSL/G2P/training gotchas.

## Licensing

The **code in this repository is MIT-licensed** (see [`LICENSE`](LICENSE)). It was
reviewed against every dependency to confirm MIT conformance — full inventory in
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Key points:

| Item | License / terms |
|---|---|
| This project's code | **MIT** |
| Bundled `inference/kokoro/` library | Apache-2.0 (retained; see `inference/kokoro/LICENSE`) |
| [phonikud](https://github.com/thewh1teagle/phonikud) G2P (dependency) | **CC BY 4.0 — attribution required** (given below) |
| Kokoro-82M base model / StyleTTS2 / kikiri-tts | Apache-2.0 / MIT / Apache-2.0 |
| **SASPEECH dataset + the fine-tuned weights** | ⛔ **Non-commercial only** (IPBC) — see [`DATASET.md`](DATASET.md) |

> **Important:** the *code* is open (MIT), but the **training data and the model
> weights are not**. SASPEECH is owned by the Israeli Public Broadcasting
> Corporation and licensed for **non-commercial use only**; the weights are a
> derivative and inherit those terms. This repository does **not** contain the
> dataset — [`DATASET.md`](DATASET.md) tells you how to download it and what the
> terms are.

## Attribution

- **phonikud** (Hebrew G2P) — Yakov Kolani, Maxim Melichov, Cobi Calev, Morris
  Alper — https://github.com/thewh1teagle/phonikud (CC BY 4.0).
- **Kokoro-82M** — hexgrad — https://huggingface.co/hexgrad/Kokoro-82M (Apache-2.0).
- **StyleTTS2** — Yinghao Aaron Li — https://github.com/yl4579/StyleTTS2 (MIT).
- **kikiri-tts** recipe — semidark — https://github.com/semidark/kikiri-tts (Apache-2.0).
- **SASPEECH / Robo-Shaul** — Sharoni, Shenberg, Cooper; © IPBC — https://openslr.org/134/.

See [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff).
