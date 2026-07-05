#!/usr/bin/env bash
# =============================================================================
# run_training.sh — End-to-end Kokoro-82M Hebrew fine-tuning driver
# =============================================================================
# Steps (each is idempotent / skippable):
#   1. prepare   : SASPEECH -> 24 kHz wavs + phonemized train/val/OOD lists
#   2. weights   : download Kokoro-82M base weights + convert to StyleTTS2 format
#   3. smoke     : 2-step dry run to catch NaNs / shape errors before long runs
#   4. stage1    : StyleTTS2 stage-1 training (acoustic + alignment)
#   5. stage2    : StyleTTS2 stage-2 training (prosody + SLM adversarial)
#
# Usage (from WSL):
#   bash run_training.sh prepare
#   bash run_training.sh weights
#   bash run_training.sh smoke
#   bash run_training.sh stage1
#   bash run_training.sh stage2
#   bash run_training.sh all      # prepare + weights + smoke + stage1 + stage2
# =============================================================================
set -euo pipefail

REPO_DIR="/mnt/c/Users/avris/kokoro-82-heb/recipe"
HEB_DIR="/mnt/c/Users/avris/kokoro-82-heb/hebrew"
RUN_DIR="${KOKORO_HE_RUN_DIR:-$HOME/kokoro-82-heb-run}"
VENV="$RUN_DIR/venv"
SRC_DATASET="${SASPEECH_DIR:-/mnt/c/Users/avris/saspeech_gold_standard}"
# CONFIG is overridable so the same driver can run the gold flow or the
# stage-1-on-automatic flow (KOKORO_HE_CONFIG=.../config_hebrew_stage1_auto.yml).
CONFIG="${KOKORO_HE_CONFIG:-$HEB_DIR/config_hebrew_ft.yml}"
STYLE="$REPO_DIR/StyleTTS2"
AUTO_SRC="${SASPEECH_AUTO_DIR:-$HOME/saspeech_automatic_dl/saspeech_automatic_data}"

export STYLETTS2_DIR="$STYLE"      # used by hebrew_g2p to load the 178-token vocab
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1           # avoid native threading-contention SIGSEGV in WSL stage 2
export MKL_NUM_THREADS=1
export PYTHONFAULTHANDLER=1        # dump Python stack on SIGSEGV (diagnose stage 2 crash)

# shellcheck disable=SC1091
source "$VENV/bin/activate"

step="${1:-all}"

prepare() {
    echo ">>> [prepare] Building GOLD dataset from $SRC_DATASET"
    python "$HEB_DIR/prepare_hebrew.py" --src "$SRC_DATASET" --run-dir "$RUN_DIR"
}

prepare_auto() {
    echo ">>> [prepare_auto] Building AUTOMATIC dataset from $AUTO_SRC"
    # Nakdimon-vocalized at release; restore only the rows that arrive bare.
    python "$HEB_DIR/prepare_hebrew.py" --src "$AUTO_SRC" --run-dir "$RUN_DIR" \
        --format auto --out-tag _auto --restore-niqqud missing
}

# Seed the GOLD stage-2 run with the stage-1 checkpoint trained on the automatic
# set: copy first_stage.pth from the auto log_dir into the gold log_dir, which is
# where train_second.py (gold config) looks for first_stage_path.
seed_stage2_from_auto() {
    local auto_log="$RUN_DIR/logs/kokoro-hebrew-stage1-auto"
    local gold_log="$RUN_DIR/logs/kokoro-hebrew"
    local fs="$auto_log/first_stage.pth"
    if [ ! -f "$fs" ]; then
        echo "ERROR: $fs not found — run stage-1-auto first." >&2; exit 1
    fi
    mkdir -p "$gold_log"
    cp -v "$fs" "$gold_log/first_stage.pth"
    echo ">>> seeded gold stage-2 with auto stage-1 checkpoint"
}

weights() {
    echo ">>> [weights] Downloading + converting Kokoro-82M base weights"
    # prepare_training.py uses CWD-relative ./training; run it from RUN_DIR.
    ( cd "$RUN_DIR" && python "$REPO_DIR/scripts/prepare_training.py" convert-weights )
    echo ">>> [weights] Verifying phoneme vocab + weights"
    ( cd "$RUN_DIR" && python "$REPO_DIR/scripts/prepare_training.py" verify ) || true
}

ensure_accelerate() {
    # Single-GPU default config; create one non-interactively if absent.
    local cfg="$HOME/.cache/huggingface/accelerate/default_config.yaml"
    if [ ! -f "$cfg" ]; then
        mkdir -p "$(dirname "$cfg")"
        cat > "$cfg" <<'YAML'
compute_environment: LOCAL_MACHINE
distributed_type: 'NO'
mixed_precision: 'no'
num_processes: 1
use_cpu: false
YAML
        echo ">>> wrote $cfg"
    fi
}

stage1() {
    ensure_accelerate
    echo ">>> [stage1] Launching StyleTTS2 stage-1 training"
    ( cd "$STYLE" && accelerate launch train_first.py --config_path "$CONFIG" )
}

stage2() {
    ensure_accelerate
    echo ">>> [stage2] Launching StyleTTS2 stage-2 training"
    ( cd "$STYLE" && accelerate launch train_second.py --config_path "$CONFIG" )
}

smoke() {
    echo ">>> [smoke] Phonemizer + data + model load + 2 training steps"
    python "$HEB_DIR/smoke_test.py" --config "$CONFIG"
}

case "$step" in
    prepare)      prepare ;;
    prepare_auto) prepare_auto ;;
    weights)      weights ;;
    smoke)        smoke ;;
    stage1)       stage1 ;;
    stage2)       stage2 ;;
    seed_stage2_from_auto) seed_stage2_from_auto ;;
    # Supervised stage-1: the quality watcher owns the run (launch, eval each
    # checkpoint on WER+SIM, retain best.pth, early-stop, bounded self-heal).
    stage1_supervised)
        python "$HEB_DIR/quality_watcher.py" --supervise \
            --config "$HEB_DIR/config_hebrew_stage1_auto.yml" --run-dir "$RUN_DIR" ;;
    all)     prepare; weights; smoke; stage1; stage2 ;;
    # Full-30h flow: stage-1 breadth on automatic, stage-2 fine-tune on gold.
    #   bash run_training.sh prepare_auto
    #   KOKORO_HE_CONFIG=.../config_hebrew_stage1_auto.yml bash run_training.sh stage1
    #   bash run_training.sh prepare            # gold (if not already prepared)
    #   bash run_training.sh seed_stage2_from_auto
    #   bash run_training.sh stage2             # gold config (default)
    all_auto) prepare_auto
              CONFIG="$HEB_DIR/config_hebrew_stage1_auto.yml" stage1
              seed_stage2_from_auto
              stage2 ;;
    *) echo "Unknown step: $step (prepare|prepare_auto|weights|smoke|stage1|stage2|seed_stage2_from_auto|all|all_auto)"; exit 1 ;;
esac
