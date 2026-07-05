# Dataset — SASPEECH / Robo-Shaul (NOT included in this repository)

This project fine-tunes on the **SASPEECH** Hebrew speech dataset. **The audio
and transcripts are not distributed in this repository.** You must download them
yourself from the official source and agree to their terms.

## Where to download

- **OpenSLR SLR134:** https://openslr.org/134/
- Two subsets are published there:
  - `saspeech_gold_standard` — ~4 h, human-transcribed, vocalized (niqqud). Used
    for Stage-2 fine-tuning in this project.
  - `saspeech_automatic_data` — ~26 h, machine-transcribed (mostly vocalized by
    Nakdimon at release). Used for Stage-1 breadth in this project.

The dataset originates from the **Robo-Shaul** competition. Cite: Orian Sharoni,
Roee Shenberg, Erica Cooper, *"SASPEECH: A Hebrew Single Speaker Dataset for
Text-to-Speech and Voice Conversion"*, Interspeech 2023.

## License / usage restrictions — read before you use it

> ⚠️ **This dataset is NOT open source. It is restricted, non-commercial data.**

The copyright is owned **solely by the Israeli Public Broadcasting Corporation
(IPBC / תאגיד השידור הישראלי "כאן")**. The full agreement (`robo_shaul_terms.pdf`,
in Hebrew) ships with the dataset archives and is authoritative. In summary, the
data:

- may be used for **non-commercial purposes only** — **not** for commercial or
  broadcast needs;
- may **not** be used for political needs;
- may **not** be presented in a way that implies IPBC endorsement;
- may **not** be used in any way that harms or defames the speaker
  (Shaul Amsterdamski) or IPBC;
- may **not** be used in breach of applicable law.

## What this means for the model

The fine-tuned **model weights** produced from this data are a **derivative of
SASPEECH** and therefore **inherit the same non-commercial terms**. This is true
even though the *code* in this repository is MIT-licensed — code license and data
license are independent.

- The published weights are hosted on Hugging Face under a gated,
  `saspeech-noncommercial` license:
  **https://huggingface.co/avris/kokoro-hebrew-saspeech**
  (you must accept the terms there before downloading).
- If you train your own weights with these scripts, **you** are responsible for
  complying with the SASPEECH terms for both the data and any resulting model.

## How this project consumes it

`training/prepare_hebrew.py` reads either subset (`--format gold|auto|detect`),
resamples to 24 kHz mono, phonemizes with phonikud, and writes StyleTTS2
train/val lists. See `training/README.md` for the end-to-end flow. Point the
prep script at wherever you extracted the OpenSLR archives.
