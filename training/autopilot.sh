#!/usr/bin/env bash
# =============================================================================
# autopilot.sh — Drive Hebrew Kokoro training to completion, auto-rendering
# sample audio from every checkpoint as it lands.
#
# Assumes Stage 1 is ALREADY running (launched separately). This script:
#   A. Renders samples from each new epoch_1st_*.pth (CPU) until Stage 1 ends
#      (signalled by first_stage.pth appearing in the log dir).
#   B. Launches Stage 2, rendering samples from each new epoch_2nd_*.pth.
#   C. After Stage 2, extracts the final voicepack + renders a final batch.
#
# All rendering is CPU-only (CUDA_VISIBLE_DEVICES="") so the GPU stays free for
# training. Samples land in Windows at  kokoro-82-heb\samples\<checkpoint>\ .
# =============================================================================
set -uo pipefail

REPO=/mnt/c/Users/avris/kokoro-82-heb/recipe
HEB=/mnt/c/Users/avris/kokoro-82-heb/hebrew
RUN=$HOME/kokoro-82-heb-run
LOGDIR=$RUN/logs/kokoro-hebrew
SAMPLES=/mnt/c/Users/avris/kokoro-82-heb/samples
AUDIO=$RUN/dataset/audio
VOICES=$RUN/voices
FIRST_STAGE=$LOGDIR/first_stage.pth
MARK=$LOGDIR/.rendered
POLL=120

export STYLETTS2_DIR=$REPO/StyleTTS2
mkdir -p "$SAMPLES" "$MARK" "$VOICES"
source "$RUN/venv/bin/activate"

log(){ echo "[autopilot $(date +%H:%M:%S)] $*"; }

# render_ckpt <checkpoint.pth> [style_encoder_ckpt]
render_ckpt(){
    local ckpt="$1" style="${2:-}" name out vp
    name=$(basename "$ckpt" .pth)
    [ -f "$MARK/$name" ] && return 0          # already rendered
    out="$SAMPLES/$name"; vp="$VOICES/he_${name}.pt"
    mkdir -p "$out"
    log "rendering $name (CPU)"
    local style_arg=()
    [ -n "$style" ] && [ -f "$style" ] && style_arg=(--style-encoder-model "$style")
    CUDA_VISIBLE_DEVICES="" python "$REPO/scripts/extract_voicepack.py" \
        --model "$ckpt" --audio-dir "$AUDIO" --output "$vp" \
        --num-samples 40 --device cpu "${style_arg[@]}" >"$out/extract.log" 2>&1
    CUDA_VISIBLE_DEVICES="" python "$HEB/test_inference_hebrew.py" \
        --checkpoint "$ckpt" --voicepack "$vp" \
        --output-dir "$out" --device cpu >"$out/synth.log" 2>&1
    rm -f "$out/kokoro_hebrew_converted.pth"
    touch "$MARK/$name"
    log "done $name -> $out"
}

newest(){ ls -t "$LOGDIR"/$1 2>/dev/null | head -1; }

# ── Phase A: sample Stage 1 checkpoints until first_stage.pth appears ────────
log "Phase A: watching Stage 1 checkpoints"
while [ ! -f "$FIRST_STAGE" ]; do
    for c in "$LOGDIR"/epoch_1st_*.pth; do [ -f "$c" ] && render_ckpt "$c"; done
    sleep "$POLL"
done
for c in "$LOGDIR"/epoch_1st_*.pth; do [ -f "$c" ] && render_ckpt "$c"; done
log "Stage 1 complete (first_stage.pth present)"

# ── Phase B: launch Stage 2, sample its checkpoints ──────────────────────────
if ! ls "$LOGDIR"/epoch_2nd_*.pth >/dev/null 2>&1; then
    log "Phase B: launching Stage 2"
    bash "$HEB/run_training.sh" stage2 > "$RUN/stage2.log" 2>&1 &
    S2_PID=$!
else
    log "Phase B: Stage 2 checkpoints already exist; not relaunching"
    S2_PID=""
fi

while [ -n "$S2_PID" ] && kill -0 "$S2_PID" 2>/dev/null; do
    for c in "$LOGDIR"/epoch_2nd_*.pth; do [ -f "$c" ] && render_ckpt "$c" "$FIRST_STAGE"; done
    sleep "$POLL"
done
for c in "$LOGDIR"/epoch_2nd_*.pth; do [ -f "$c" ] && render_ckpt "$c" "$FIRST_STAGE"; done
log "Stage 2 finished"

# ── Phase C: final voicepack + final samples ─────────────────────────────────
FINAL_CKPT=$(newest "epoch_2nd_*.pth"); [ -z "$FINAL_CKPT" ] && FINAL_CKPT="$FIRST_STAGE"
log "Phase C: final voicepack from $(basename "$FINAL_CKPT")"
CUDA_VISIBLE_DEVICES="" python "$REPO/scripts/extract_voicepack.py" \
    --model "$FINAL_CKPT" --style-encoder-model "$FIRST_STAGE" \
    --audio-dir "$AUDIO" --output "$VOICES/he_shaul_final.pt" \
    --num-samples 200 --device cpu > "$RUN/final_voicepack.log" 2>&1
CUDA_VISIBLE_DEVICES="" python "$HEB/test_inference_hebrew.py" \
    --checkpoint "$FINAL_CKPT" --voicepack "$VOICES/he_shaul_final.pt" \
    --output-dir "$SAMPLES/FINAL" --device cpu > "$SAMPLES/FINAL/synth.log" 2>&1
rm -f "$SAMPLES/FINAL/kokoro_hebrew_converted.pth"
log "AUTOPILOT COMPLETE. Final voicepack: $VOICES/he_shaul_final.pt"
log "Final samples: $SAMPLES/FINAL"
