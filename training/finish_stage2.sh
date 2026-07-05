#!/usr/bin/env bash
# =============================================================================
# finish_stage2.sh — Watch an already-running Stage 2, sample its checkpoints,
# and produce a final voicepack. Falls back to the Stage 1 model (first_stage.pth)
# if Stage 2 crashes before saving any epoch_2nd checkpoint.
# Does NOT launch Stage 2 itself.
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
export OMP_NUM_THREADS=1
mkdir -p "$SAMPLES" "$MARK" "$VOICES"
source "$RUN/venv/bin/activate"
log(){ echo "[finish $(date +%H:%M:%S)] $*"; }

render_ckpt(){
    local ckpt="$1" style="${2:-}" name out vp
    name=$(basename "$ckpt" .pth)
    [ -f "$MARK/$name" ] && return 0
    out="$SAMPLES/$name"; vp="$VOICES/he_${name}.pt"; mkdir -p "$out"
    log "rendering $name (CPU)"
    local sa=(); [ -n "$style" ] && [ -f "$style" ] && sa=(--style-encoder-model "$style")
    CUDA_VISIBLE_DEVICES="" python "$REPO/scripts/extract_voicepack.py" \
        --model "$ckpt" --audio-dir "$AUDIO" --output "$vp" \
        --num-samples 40 --device cpu "${sa[@]}" >"$out/extract.log" 2>&1
    CUDA_VISIBLE_DEVICES="" python "$HEB/test_inference_hebrew.py" \
        --checkpoint "$ckpt" --voicepack "$vp" --output-dir "$out" --device cpu >"$out/synth.log" 2>&1
    rm -f "$out/kokoro_hebrew_converted.pth"; touch "$MARK/$name"; log "done $name"
}
newest(){ ls -t "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | head -1; }

# Wait briefly for Stage 2 to be running.
for i in $(seq 1 10); do pgrep -f "[t]rain_second" >/dev/null && break; sleep 6; done

log "watching Stage 2 checkpoints"
while pgrep -f "[t]rain_second" >/dev/null; do
    for c in "$LOGDIR"/epoch_2nd_*.pth; do [ -f "$c" ] && render_ckpt "$c" "$FIRST_STAGE"; done
    sleep "$POLL"
done
for c in "$LOGDIR"/epoch_2nd_*.pth; do [ -f "$c" ] && render_ckpt "$c" "$FIRST_STAGE"; done

# Final voicepack: prefer newest Stage 2 checkpoint, else fall back to Stage 1.
FINAL=$(newest)
if [ -n "$FINAL" ]; then
    log "Stage 2 produced checkpoints; final from $(basename "$FINAL")"
    STYLE_ARG=(--style-encoder-model "$FIRST_STAGE")
else
    log "Stage 2 saved NO checkpoint (likely crashed). Falling back to Stage 1 (first_stage.pth)."
    FINAL=$FIRST_STAGE; STYLE_ARG=()
fi
CUDA_VISIBLE_DEVICES="" python "$REPO/scripts/extract_voicepack.py" \
    --model "$FINAL" "${STYLE_ARG[@]}" --audio-dir "$AUDIO" \
    --output "$VOICES/he_shaul_final_stage2.pt" --num-samples 40 --device cpu \
    > "$RUN/final_voicepack.log" 2>&1 && log "final voicepack OK" || log "final voicepack FAILED (see final_voicepack.log)"
mkdir -p "$SAMPLES/FINAL_stage2"
CUDA_VISIBLE_DEVICES="" python "$HEB/test_inference_hebrew.py" \
    --checkpoint "$FINAL" --voicepack "$VOICES/he_shaul_final_stage2.pt" \
    --output-dir "$SAMPLES/FINAL_stage2" --device cpu > "$SAMPLES/FINAL_stage2/synth.log" 2>&1 && log "final samples OK" || log "final samples FAILED (see $SAMPLES/FINAL_stage2/synth.log)"
rm -f "$SAMPLES/FINAL_stage2/kokoro_hebrew_converted.pth"
# Report stage2 outcome.
if grep -q "Epoch \[20/20\]" "$RUN/stage2.log" 2>/dev/null; then
    log "STAGE 2 COMPLETED ALL 20 EPOCHS."
elif grep -qi "SIGSEGV" "$RUN/stage2.log" 2>/dev/null; then
    log "STAGE 2 CRASHED (SIGSEGV). Final model = $(basename "$FINAL")."
else
    log "STAGE 2 ended early. Final model = $(basename "$FINAL")."
fi
log "FINISH COMPLETE. voicepack=$VOICES/he_shaul_final.pt  samples=$SAMPLES/FINAL"
