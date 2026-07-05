#!/usr/bin/env bash
# =============================================================================
# setup_wsl.sh — One-time WSL environment setup for Kokoro-82M Hebrew fine-tuning
# =============================================================================
# Creates a Python 3.12 venv in the WSL-native filesystem (fast I/O) and installs
# every dependency needed for StyleTTS2-based training + Kokoro inference.
#
# No `sudo` is required:
#   * uv (installed via curl to ~/.local/bin) creates the venv + manages Python,
#     so the missing system python3.12-venv/ensurepip package is irrelevant.
#   * espeak-ng is provided by the `espeakng-loader` pip package (bundles the
#     shared library + voice data, incl. Hebrew).
#   * libsndfile ships inside the `soundfile` wheel.
#
# Run from WSL:   bash setup_wsl.sh
# =============================================================================
set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
# Code lives on the Windows drive (editable from Windows); the venv + data +
# checkpoints live on the WSL-native disk because /mnt/c is very slow for the
# per-step dataloader and for writing 300 MB checkpoints.
REPO_DIR="/mnt/c/Users/avris/kokoro-82-heb/recipe"
RUN_DIR="${KOKORO_HE_RUN_DIR:-$HOME/kokoro-82-heb-run}"
VENV="$RUN_DIR/venv"

echo "=============================================================="
echo " Kokoro-82M Hebrew — WSL environment setup"
echo " REPO_DIR = $REPO_DIR"
echo " RUN_DIR  = $RUN_DIR"
echo " venv     = $VENV"
echo "=============================================================="

# ── Sanity checks ──────────────────────────────────────────────────────────
[ -d "$REPO_DIR/StyleTTS2" ] || { echo "ERROR: StyleTTS2 submodule missing at $REPO_DIR/StyleTTS2 (clone with --recurse-submodules)"; exit 1; }

# ── Directory layout (WSL-native) ────────────────────────────────────────────
mkdir -p "$RUN_DIR"/{dataset/audio,training,logs,voices,test_output}

# ── uv (no sudo; standalone) ─────────────────────────────────────────────────
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null; then
    echo ">> Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

# ── Virtual environment ──────────────────────────────────────────────────────
# Use a uv-MANAGED CPython (not the system python3.12): the system interpreter
# lacks dev headers (Python.h), which breaks building monotonic_align, and we
# can't `apt install python3.12-dev` without sudo. uv's standalone builds ship
# the headers. Guard on activate (a half-created venv has bin/ but no activate).
echo ">> Ensuring uv-managed CPython 3.12"
uv python install 3.12 || true
if [ ! -f "$VENV/bin/activate" ]; then
    echo ">> Creating venv via uv (managed Python 3.12)"
    rm -rf "$VENV"
    uv venv "$VENV" --python 3.12 --python-preference only-managed
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# uv pip installs into the active venv ($VIRTUAL_ENV); no pip needed inside it.
pip() { uv pip "$@"; }

# ── PyTorch (CUDA 12.4 wheels — works on RTX 40-series / Ada sm_89) ──────────
echo ">> Installing PyTorch (CUDA 12.4)"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# ── Pin numpy < 2 (avoids numba/librosa ABI breakage — classic StyleTTS2 trap) ─
pip install "numpy<2" "scipy"

# ── StyleTTS2 training dependencies ──────────────────────────────────────────
echo ">> Installing StyleTTS2 training deps"
pip install \
    accelerate transformers tensorboard \
    munch pyyaml "librosa>=0.10,<0.11" pydub nltk matplotlib \
    einops einops-exts tqdm Cython huggingface_hub soundfile \
    pandas ipython

# ── monotonic_align (StyleTTS2 alignment extension) ──────────────────────────
echo ">> Installing monotonic_align"
pip install "git+https://github.com/resemble-ai/monotonic_align.git"

# ── Hebrew G2P: phonikud (vocalized Hebrew -> IPA, rule-based FST) ────────────
# espeak-ng's Hebrew voice is unusable (niqqud makes it fall back to English).
# phonikud consumes niqqud and emits IPA that maps cleanly to Kokoro's vocab.
echo ">> Installing phonikud (Hebrew G2P)"
pip install phonikud
# misaki comes in via kokoro; install base misaki explicitly for inference G2P
# of any embedded English/numbers.
pip install misaki

# ── Kokoro (inference only — KModel/KPipeline) ───────────────────────────────
echo ">> Installing kokoro (for inference)"
pip install kokoro

# ── Pin transformers < 5 ─────────────────────────────────────────────────────
# StyleTTS2's PL-BERT/WavLM loaders and kokoro target the transformers 4.x API;
# 5.x has breaking changes. Force a compatible version LAST so nothing bumps it.
echo ">> Pinning transformers < 5"
pip install "transformers>=4.44,<5"

# ── Verify CUDA + espeak Hebrew ──────────────────────────────────────────────
echo ">> Verifying install"
python - <<'PY'
import torch
print("torch:", torch.__version__, "| CUDA avail:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-gpu")
import numpy, soundfile, librosa
print("numpy:", numpy.__version__, "| soundfile:", soundfile.__version__, "| librosa:", librosa.__version__)
import transformers
print("transformers:", transformers.__version__)
# Hebrew G2P sanity check (vocalized -> IPA).
from phonikud import phonemize
print("phonikud he OK ->", repr(phonemize("שָׁלוֹם עוֹלָם")))
PY

echo "=============================================================="
echo " Setup complete. venv: $VENV"
echo "=============================================================="
