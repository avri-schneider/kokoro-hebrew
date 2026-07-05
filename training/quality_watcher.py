#!/usr/bin/env python3
"""
quality_watcher.py — closed quality loop for Kokoro-Hebrew stage-1 training.
===========================================================================
Runs on CPU alongside GPU training. For each new checkpoint it renders the
fixed eval set, scores WER (what is said) + speaker-similarity (who says it),
logs the trend, retains best.pth, and — on a CONFIRMED, smoothed regression —
self-heals: rolls back to best.pth and resumes training with a halved LR
(bounded to N interventions, then hands back). Single-checkpoint noise dips do
NOT trigger anything.

Autonomy = "Safe + bounded rollback":
  * always: best-checkpoint retention + early-stop on sustained no-improvement
  * on confirmed regression: rollback + LR cut, capped at --max-interventions
  * every action appended to quality_log.csv and heal_actions.log

Modes:
  --self-test                 validate the decision core (no training/GPU)
  --eval-checkpoint <pth>     render+score ONE checkpoint, print result
  --supervise                 own the stage-1 lifecycle (launch, watch, heal)
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HEB_DIR))


# ─────────────────────────── decision core (pure) ───────────────────────────
def combined_score(wer: float, sim: float, ceiling: float,
                   w_wer: float = 0.5, w_sim: float = 0.5) -> float:
    """Map (WER↓, SIM↑) into a single [0,1] quality score, higher = better.
    WER term = 1-WER (clamped). SIM term = sim/ceiling (clamped)."""
    wer_term = max(0.0, 1.0 - max(0.0, min(1.0, wer)))
    sim_term = max(0.0, min(1.0, sim / ceiling)) if ceiling > 0 else 0.0
    return w_wer * wer_term + w_sim * sim_term


@dataclass
class Decision:
    action: str                 # "continue" | "early_stop" | "rollback"
    best_idx: int
    reason: str


def analyze(scores: list[float], *, patience: int = 4, regress_k: int = 3,
            min_delta: float = 0.03) -> Decision:
    """Decide what to do given the score history (higher = better).

    rollback  : the last `regress_k` scores are ALL below (best - min_delta)
                — a sustained decline, not a single noise dip.
    early_stop: no new best for `patience` checkpoints (plateau).
    continue  : otherwise.
    """
    n = len(scores)
    best_idx = max(range(n), key=lambda i: scores[i]) if n else -1
    if n < 2:
        return Decision("continue", best_idx, "need more points")
    best = scores[best_idx]
    # confirmed regression: a full window strictly below best-by-margin
    if n >= regress_k and all(s < best - min_delta for s in scores[-regress_k:]):
        return Decision("rollback", best_idx,
                        f"last {regress_k} all < best-{min_delta:.3f} (best@{best_idx})")
    if (n - 1 - best_idx) >= patience:
        return Decision("early_stop", best_idx,
                        f"no improvement for {patience} checkpoints (best@{best_idx})")
    return Decision("continue", best_idx, f"best@{best_idx}={best:.3f}")


# ─────────────────────────── per-checkpoint eval ────────────────────────────
@dataclass
class Paths:
    run_dir: Path
    repo: Path = Path("/mnt/c/Users/avris/kokoro-82-heb/recipe")
    heb: Path = HEB_DIR
    audio_ref: Path = field(init=False)   # real Shaul refs for SIM + voicepack
    log_dir: Path = field(init=False)

    def __post_init__(self):
        self.audio_ref = self.run_dir / "dataset" / "audio"
        self.log_dir = self.run_dir / "logs" / "kokoro-hebrew-stage1-auto"


def _run_step(cmd: list[str], env: dict, errlog: Path,
              retries: int = 2, delay: int = 20) -> tuple[bool, str | None]:
    """Run a render subprocess with bounded retries. On final failure, persist
    the FULL stdout+stderr to errlog and return a short tail — never swallow it.
    Retries exist because renders share CPU with training and can fail
    transiently at epoch boundaries (validation + checkpoint-save + next-epoch
    spin-up spike)."""
    last = None
    for attempt in range(retries + 1):
        last = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if last.returncode == 0:
            return True, None
        if attempt < retries:
            time.sleep(delay)
    out = (last.stdout or "") + (last.stderr or "")
    with open(errlog, "a") as f:
        f.write(f"\n===== FAILED (rc={last.returncode}) after {retries + 1} attempts =====\n")
        f.write("cmd: " + " ".join(cmd) + "\n")
        f.write(out + "\n")
    tail = "\n".join(out.strip().splitlines()[-8:])
    return False, tail


def render_checkpoint(ckpt: Path, out_dir: Path, paths: Paths,
                      style_model: Path | None = None) -> tuple[bool, str | None]:
    """Extract a voicepack and synth the eval sentences (CPU). Returns
    (ok, error_detail); error_detail is None on success, else the failing
    subprocess's stderr tail (full log at <out_dir>/render_error.log)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    errlog = out_dir / "render_error.log"
    vp = out_dir / "voicepack.pt"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "STYLETTS2_DIR": str(paths.repo / "StyleTTS2"), "OMP_NUM_THREADS": "1"}
    ex = [sys.executable, str(paths.repo / "scripts" / "extract_voicepack.py"),
          "--model", str(ckpt), "--audio-dir", str(paths.audio_ref),
          "--output", str(vp), "--num-samples", "40", "--device", "cpu"]
    if style_model and style_model.exists():
        ex += ["--style-encoder-model", str(style_model)]
    ok, err = _run_step(ex, env, errlog)
    if not ok:
        return False, f"extract_voicepack: {err}"
    syn = [sys.executable, str(paths.heb / "test_inference_hebrew.py"),
           "--checkpoint", str(ckpt), "--voicepack", str(vp),
           "--output-dir", str(out_dir), "--device", "cpu"]
    ok, err = _run_step(syn, env, errlog)
    # test_inference_hebrew.py leaves a 313MB kokoro_hebrew_converted.pth
    # intermediate in the output dir — delete it so each eval folder stays ~1MB
    # (5 wavs + voicepack), not ~314MB. (finish_stage2.sh does the same rm.)
    conv = out_dir / "kokoro_hebrew_converted.pth"
    if conv.exists():
        conv.unlink()
    if not ok:
        return False, f"test_inference: {err}"
    return True, None


class Scorer:
    """Loads Whisper + the speaker-sim reference once; scores a sample dir."""
    def __init__(self, paths: Paths, n_ref: int = 80, whisper_model: str = "large-v3"):
        from faster_whisper import WhisperModel
        import speaker_similarity as ss
        from judge_samples import TARGETS, norm, wer
        self.ss, self.TARGETS, self.norm, self.wer = ss, TARGETS, norm, wer
        self.whisper = WhisperModel(whisper_model, device="cpu", compute_type="int8")
        self.centroid, self.ceiling, _ = ss.reference_centroid(
            str(paths.audio_ref), n=n_ref)

    def score(self, sample_dir: str):
        # WER over he_test_*.wav
        wavs = sorted(glob.glob(os.path.join(sample_dir, "he_test_*.wav")))
        wers = []
        for i, w in enumerate(wavs):
            segs, _ = self.whisper.transcribe(w, language="he", beam_size=5)
            hyp = "".join(s.text for s in segs).strip()
            if i < len(self.TARGETS):
                wers.append(self.wer(self.norm(self.TARGETS[i]), self.norm(hyp)))
        mean_wer = sum(wers) / len(wers) if wers else 1.0
        sim_r = self.ss.score_dir(sample_dir, self.centroid)
        sim = sim_r[0] if sim_r else 0.0
        return {"wer": mean_wer, "sim": sim, "ceiling": self.ceiling,
                "score": combined_score(mean_wer, sim, self.ceiling)}


# ───────────────────────────── supervisor loop ──────────────────────────────
def log_action(paths: Paths, msg: str):
    line = f"[{int(time.time())}] {msg}"
    with open(paths.log_dir / "heal_actions.log", "a") as f:
        f.write(line + "\n")
    print(">>>", line, flush=True)


def prune_epoch_ckpts(log_dir: Path, keep_last: int, paths: "Paths"):
    """Delete old epoch_1st_*.pth beyond the newest `keep_last`. best.pth and
    latest.pth are SEPARATE filenames (copies), so they're never touched — the
    best model and the resume point always survive. quality_log.csv already
    holds every checkpoint's score, so pruned .pth are pure dead weight.
    keep_last<0 disables pruning."""
    if keep_last < 0:
        return
    ckpts = sorted(glob.glob(str(log_dir / "epoch_1st_*.pth")))
    for old in ckpts[:-keep_last] if keep_last else ckpts:
        try:
            freed = os.path.getsize(old) / 1e9
            os.remove(old)
            log_action(paths, f"pruned {os.path.basename(old)} (-{freed:.2f} GB)")
        except OSError:
            pass


def append_csv(csv_path: Path, row: dict):
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def launch_training(paths: Paths, config: Path, lr_scale: float) -> subprocess.Popen:
    env = {**os.environ, "KOKORO_HE_CONFIG": str(config),
           "KOKORO_LR_SCALE": str(lr_scale)}
    cmd = ["bash", str(paths.heb / "run_training.sh"), "stage1"]
    # New session -> its own process group, so _terminate can kill the WHOLE tree
    # (bash -> accelerate -> python), not just the bash wrapper.
    return subprocess.Popen(cmd, env=env, start_new_session=True)


def strip_optimizer(src: Path, dst: Path, keep_discriminators: bool = False):
    """Write a slim checkpoint: drop optimizer state (57% of the file, only
    needed to resume training) and optionally the training-only discriminators
    (mpd/msd/wd). For archiving/shipping the final best.pth."""
    import torch
    st = torch.load(src, map_location="cpu")
    net = st["net"]
    if not keep_discriminators:
        net = {k: v for k, v in net.items() if k not in ("mpd", "msd", "wd")}
    slim = {"net": net, "epoch": st.get("epoch"), "iters": st.get("iters")}
    torch.save(slim, dst)
    a, b = os.path.getsize(src) / 1e9, os.path.getsize(dst) / 1e9
    print(f"stripped {src.name}: {a:.2f} GB -> {b:.2f} GB ({b/a*100:.0f}%)  {dst}")


def supervise(paths: Paths, config: Path, *, poll: int, patience: int,
              regress_k: int, min_delta: float, max_interventions: int,
              n_ref: int, whisper_model: str, keep_last: int, max_crashes: int):
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = paths.log_dir / "quality_log.csv"
    best_pth = paths.log_dir / "best.pth"
    scorer = Scorer(paths, n_ref=n_ref, whisper_model=whisper_model)
    log_action(paths, f"ceiling(real-vs-real)={scorer.ceiling:.3f}")

    lr_scale = 1.0
    interventions = 0
    crashes = 0
    seen: set[str] = set()
    render_fails: dict[str, int] = {}   # per-checkpoint failed-render count
    MAX_RENDER_FAILS = 3                 # give up on a checkpoint after this many polls
    scores: list[float] = []
    best_score = -1.0

    proc = launch_training(paths, config, lr_scale)
    log_action(paths, f"launched stage-1 (lr_scale={lr_scale})")

    while True:
        alive = proc.poll() is None
        ckpts = sorted(glob.glob(str(paths.log_dir / "epoch_1st_*.pth")))
        for ck in ckpts:
            name = os.path.basename(ck)
            if name in seen:
                continue
            out = paths.log_dir / "eval" / name.replace(".pth", "")
            ok, err = render_checkpoint(Path(ck), out, paths,
                                        style_model=paths.log_dir / "first_stage.pth")
            if not ok:
                # Do NOT mark seen — a transient render failure (CPU contention
                # at the epoch boundary) must be retried on the next poll, not
                # silently dropped forever. Give up only after MAX_RENDER_FAILS.
                render_fails[name] = render_fails.get(name, 0) + 1
                n = render_fails[name]
                log_action(paths, f"render FAILED for {name} (attempt {n}/"
                           f"{MAX_RENDER_FAILS}): {err} | full log: {out}/render_error.log")
                if n >= MAX_RENDER_FAILS:
                    seen.add(name)
                    log_action(paths, f"giving up on {name} after {n} render failures")
                continue
            seen.add(name)
            m = scorer.score(str(out))
            scores.append(m["score"])
            append_csv(csv_path, {"checkpoint": name, "wer": f"{m['wer']:.3f}",
                                  "sim": f"{m['sim']:.3f}", "score": f"{m['score']:.3f}",
                                  "ceiling": f"{m['ceiling']:.3f}"})
            if m["score"] > best_score:
                best_score = m["score"]
                shutil.copy2(ck, best_pth)
                log_action(paths, f"{name}: score={m['score']:.3f} WER={m['wer']:.2f} "
                                  f"SIM={m['sim']:.3f}  -> NEW BEST")
            else:
                log_action(paths, f"{name}: score={m['score']:.3f} WER={m['wer']:.2f} "
                                  f"SIM={m['sim']:.3f}")
            prune_epoch_ckpts(paths.log_dir, keep_last, paths)

            d = analyze(scores, patience=patience, regress_k=regress_k,
                        min_delta=min_delta)
            if d.action == "rollback":
                if interventions < max_interventions:
                    interventions += 1
                    lr_scale *= 0.5
                    log_action(paths, f"REGRESSION ({d.reason}); intervention "
                               f"{interventions}/{max_interventions}: rollback to "
                               f"best.pth, lr_scale->{lr_scale}")
                    _terminate(proc)
                    shutil.copy2(best_pth, paths.log_dir / "latest.pth")  # resume point
                    scores = [best_score]        # reset trend from the restored best
                    proc = launch_training(paths, config, lr_scale)
                else:
                    log_action(paths, f"REGRESSION but interventions exhausted "
                               f"({max_interventions}); STOPPING, ship best.pth")
                    _terminate(proc)
                    return _finish(paths, best_pth, best_score)
            elif d.action == "early_stop":
                log_action(paths, f"EARLY STOP ({d.reason}); ship best.pth")
                _terminate(proc)
                return _finish(paths, best_pth, best_score)

        if not alive and not _pending(ckpts, seen):
            # Distinguish a normal finish from a crash. train_first.py writes
            # first_stage.pth only after completing all epochs → its presence
            # means "done". Otherwise the process died early (e.g. the known
            # iSTFTNet SIGSEGV): relaunch, and train_first auto-resumes from
            # latest.pth. Bounded so a hard-broken run can't loop forever.
            if (paths.log_dir / "first_stage.pth").exists():
                log_action(paths, f"training completed (rc={proc.returncode}); ship best")
                return _finish(paths, best_pth, best_score)
            if crashes < max_crashes:
                crashes += 1
                log_action(paths, f"training exited early (rc={proc.returncode}) — CRASH "
                           f"{crashes}/{max_crashes}; relaunch, resume from latest.pth")
                proc = launch_training(paths, config, lr_scale)
                time.sleep(poll)
                continue
            log_action(paths, f"crash budget exhausted ({max_crashes}); ship best")
            return _finish(paths, best_pth, best_score)
        time.sleep(poll)


def _pending(ckpts, seen):
    return any(os.path.basename(c) not in seen for c in ckpts)


def _terminate(proc: subprocess.Popen):
    """Kill the whole training process group and wait for it to actually exit —
    a rollback must not leave an orphan training run competing for the GPU."""
    import signal
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=30)


def _finish(paths: Paths, best_pth: Path, best_score: float):
    log_action(paths, f"DONE. best.pth score={best_score:.3f} at {best_pth}")
    return {"best": str(best_pth), "best_score": best_score}


# ─────────────────────────────── self-test ──────────────────────────────────
def self_test():
    # historical stage-1 speaker-sim series (has real noise dips at idx 2,6,9)
    hist = [0.622, 0.663, 0.626, 0.653, 0.675, 0.750, 0.696, 0.710, 0.720, 0.709]
    d = analyze(hist, patience=4, regress_k=3, min_delta=0.03)
    assert d.best_idx == 5, f"best should be idx5 (0.750), got {d.best_idx}"
    assert d.action != "rollback", f"noise dips must NOT trigger rollback, got {d}"
    print(f"[1] historical series: best@{d.best_idx}=0.750, action={d.action} ✓ (no false rollback)")

    # single dip after a peak -> continue (not rollback)
    assert analyze([0.5, 0.6, 0.7, 0.65], regress_k=3).action == "continue"
    print("[2] single dip -> continue ✓")

    # sustained decline -> rollback
    d3 = analyze([0.5, 0.7, 0.66, 0.64, 0.62], regress_k=3, min_delta=0.03)
    assert d3.action == "rollback", d3
    print(f"[3] sustained 3-checkpoint decline -> {d3.action} ✓ (best@{d3.best_idx})")

    # plateau -> early stop
    d4 = analyze([0.3, 0.8, 0.79, 0.79, 0.79, 0.79], patience=4, regress_k=3, min_delta=0.03)
    assert d4.action == "early_stop", d4
    print(f"[4] plateau -> {d4.action} ✓ (best@{d4.best_idx})")

    # combined score sanity
    s_good = combined_score(wer=0.03, sim=0.755, ceiling=0.785)
    s_bad = combined_score(wer=0.40, sim=0.60, ceiling=0.785)
    assert s_good > s_bad
    print(f"[5] combined score: good={s_good:.3f} > bad={s_bad:.3f} ✓")
    print("\nALL SELF-TESTS PASSED")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=os.path.expanduser("~/kokoro-82-heb-run"))
    ap.add_argument("--config", default=str(HEB_DIR / "config_hebrew_stage1_auto.yml"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval-checkpoint")
    ap.add_argument("--supervise", action="store_true")
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--regress-k", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=0.03)
    ap.add_argument("--max-interventions", type=int, default=2)
    ap.add_argument("--max-crashes", type=int, default=20,
                    help="auto-relaunch (resume from latest.pth) up to N times on "
                         "unexpected training exit, e.g. the intermittent SIGSEGV")
    ap.add_argument("--keep-last", type=int, default=2,
                    help="keep only the newest N epoch checkpoints (best/latest "
                         "always survive); 0=keep none, -1=keep all")
    ap.add_argument("--n-ref", type=int, default=80)
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--strip", nargs=2, metavar=("SRC", "DST"),
                    help="write a slim inference checkpoint (drop optimizer + "
                         "discriminators) and exit")
    args = ap.parse_args()

    if args.self_test:
        self_test(); return
    if args.strip:
        strip_optimizer(Path(args.strip[0]), Path(args.strip[1])); return

    paths = Paths(run_dir=Path(os.path.expanduser(args.run_dir)))
    if args.eval_checkpoint:
        scorer = Scorer(paths, n_ref=args.n_ref, whisper_model=args.whisper_model)
        out = paths.log_dir / "eval" / "adhoc"
        ok, err = render_checkpoint(Path(args.eval_checkpoint), out, paths,
                                    style_model=paths.log_dir / "first_stage.pth")
        if not ok:
            sys.exit(f"render failed: {err}\n(full log: {out}/render_error.log)")
        m = scorer.score(str(out))
        print(f"WER={m['wer']:.3f}  SIM={m['sim']:.3f}  ceiling={m['ceiling']:.3f}  "
              f"combined={m['score']:.3f}")
        return

    if args.supervise:
        supervise(paths, Path(args.config), poll=args.poll, patience=args.patience,
                  regress_k=args.regress_k, min_delta=args.min_delta,
                  max_interventions=args.max_interventions, n_ref=args.n_ref,
                  whisper_model=args.whisper_model, keep_last=args.keep_last,
                  max_crashes=args.max_crashes)
        return

    ap.error("choose --self-test | --eval-checkpoint | --supervise")


if __name__ == "__main__":
    main()
