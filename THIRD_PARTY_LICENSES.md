# Third-Party Licenses (SBOM)

This repository's own code is released under the **MIT License** (see `LICENSE`).
It bundles, depends on, and references the third-party components inventoried
below. This list was reviewed to confirm that distributing this project's code
under MIT is compatible with every component's license.

## Summary of conformance

| Verdict | Component(s) |
|---|---|
| ✅ MIT-compatible, permissive | Kokoro (Apache-2.0), StyleTTS2 (MIT), kikiri-tts recipe (Apache-2.0), misaki (Apache-2.0), torch (BSD-3), transformers (Apache-2.0), numpy (BSD-3), soundfile (BSD-3), speechbrain (Apache-2.0), faster-whisper (MIT), loguru (MIT), onnxruntime (MIT), huggingface_hub (Apache-2.0) |
| ✅ Permissive **with attribution** (given) | **phonikud (CC BY 4.0)** — attributed in `NOTICE`, `README.md`, `CITATION.cff` |
| ⚠️ No declared license — optional dependency | **phonikud-onnx** — only needed for niqqud restoration of the SASPEECH *automatic* subset; confirm terms with the author before relying on it |
| 🔶 GPL-3.0 — **runtime only, NOT bundled** | **espeak-ng**, **phonemizer** — pulled transitively by the bundled Kokoro/`misaki` espeak G2P. The Hebrew path uses **phonikud**, so espeak is only the non-Hebrew / out-of-dictionary fallback. Installed by the user into their own environment; **not redistributed in this repo**, so no copyleft obligation flows to this repository's MIT-licensed code (arm's-length aggregation, like calling `ffmpeg`) |
| ⛔ Non-commercial — **not distributed here** | **SASPEECH / Robo-Shaul dataset (IPBC)** — see `DATASET.md`. The fine-tuned **model weights** are a derivative and inherit these non-commercial terms |

**Bottom line:** the *code* in this repository is cleanly MIT. Its runtime pulls
in two GPL-3.0 tools (**espeak-ng**, **phonemizer**) as an espeak fallback for
`misaki`, but they are installed into the user's own environment and **not
redistributed here**, so they impose no obligation on this repo's MIT
distribution (arm's-length aggregation). The only *non-open* element shipped or
referenced is the **training dataset**, which is not included here — this repo
points you to download it and states its terms. The **model weights** (hosted
separately on Hugging Face, gated) carry the dataset's non-commercial terms.

---

## Bundled code (redistributed in this repo)

### `inference/kokoro/` — Kokoro inference library
- **License:** Apache License 2.0 (full text in `inference/kokoro/LICENSE`)
- **Upstream:** https://github.com/hexgrad/kokoro (hexgrad)
- **Fork used:** https://github.com/semidark/kokoro
- **Why bundled:** the Hebrew weights were trained against this specific fork's
  `weight_norm` parametrization API; upstream pip `kokoro` (0.9.x) silently
  mismatches decoder weights and produces garbled audio. Redistributed
  unmodified; Apache-2.0 attribution retained per §4 of that license.

## Model / recipe / architecture (referenced, **not** bundled)

| Component | Role | License | Link |
|---|---|---|---|
| Kokoro-82M | base model fine-tuned from | Apache-2.0 | https://huggingface.co/hexgrad/Kokoro-82M |
| StyleTTS2 | training architecture | MIT | https://github.com/yl4579/StyleTTS2 |
| kikiri-tts | fine-tuning recipe built upon | Apache-2.0 | https://github.com/semidark/kikiri-tts |

## Runtime Python dependencies

| Package | Purpose | License |
|---|---|---|
| **phonikud** | Hebrew G2P (train + inference) | **CC BY 4.0** — attribution required |
| phonikud-onnx | niqqud restoration (optional, auto-subset only) | none declared |
| misaki | phoneme tooling (pulled via kokoro) | Apache-2.0 |
| **espeak-ng** | phoneme backend for `misaki`'s espeak G2P (non-Hebrew / OOD fallback only) | **GPL-3.0** — runtime, **not bundled** |
| **phonemizer** | espeak wrapper `misaki` may load for that fallback | **GPL-3.0** — runtime, **not bundled** |
| espeakng-loader | ships the espeak-ng shared lib into the training env (`setup_wsl.sh`) | loader MIT; the **espeak-ng** binary it fetches is **GPL-3.0** |
| torch | tensor / model runtime | BSD-3-Clause |
| transformers | ALBERT / PL-BERT backbone | Apache-2.0 |
| numpy | arrays | BSD-3-Clause |
| soundfile | WAV I/O (libsndfile is dynamically linked, not bundled) | BSD-3-Clause |
| huggingface_hub | weight download | Apache-2.0 |
| loguru | logging | MIT |
| speechbrain | ECAPA-TDNN speaker-similarity metric (training only) | Apache-2.0 |
| faster-whisper | WER quality metric (training only) | MIT |
| onnxruntime | phonikud-onnx runtime (optional) | MIT |

Exact pinned versions live in the upstream recipe's `uv.lock`
(https://github.com/semidark/kikiri-tts); this project adds the Hebrew layer on
top of that environment.

## Training dataset — **not distributed**

**SASPEECH / Robo-Shaul** (speaker: Shaul Amsterdamski)
- **Source:** https://openslr.org/134/ (OpenSLR SLR134)
- **Rights holder:** Israeli Public Broadcasting Corporation (IPBC / כאן)
- **Terms:** non-commercial use only; see `DATASET.md` for the full restriction
  list and how to obtain it. The `robo_shaul_terms.pdf` shipped with the dataset
  is authoritative.
