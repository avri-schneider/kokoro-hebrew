#!/usr/bin/env python3
"""
restore_niqqud.py — Neural niqqud (diacritics) restoration for Hebrew.
=====================================================================
Wraps phonikud's ONNX diacritizer (`phonikud_onnx.Phonikud.add_diacritics`) so
UNVOCALIZED Hebrew can be phonemized by the same phonikud.phonemize G2P we use
everywhere else. phonikud emits ENHANCED diacritics (standard niqqud + stress
mark ֫ + vocal-shva marks) that feed phonikud.phonemize natively.

Why this exists: the SASPEECH *automatic* set (OpenSLR 134) is mostly already
vocalized (Nakdimon at release), but some rows come through bare; those must be
diacritized before G2P or they phonemize with missing/guessed vowels.

Validated (2026-07-03) against the gold answer-key: 100% skeleton (letters)
preserved — zero text drift — and ~3.3% segmental phoneme CER vs human niqqud
(most divergence is stress placement, where phonikud is often MORE correct).

The skeleton guard here enforces that safety property at run time: if restoring
ever changes the consonantal letters, we raise instead of corrupting the
audio<->text alignment.

Model path resolution (first hit wins):
  1. explicit `model_path` arg
  2. $PHONIKUD_MODEL
  3. ~/kokoro-82-heb-run/models/phonikud-1.0.int8.onnx
Download once from:
  https://huggingface.co/thewh1teagle/phonikud-onnx/resolve/main/phonikud-1.0.int8.onnx
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# Hebrew consonant range (alef..tav). Used for the drift guard.
_LETTERS = re.compile(r"[א-ת]")
# Niqqud / cantillation range — anything phonikud may add.
_NIQQUD = re.compile(r"[֑-ׇ]")

_DEFAULT_MODEL = "~/kokoro-82-heb-run/models/phonikud-1.0.int8.onnx"

_model = None  # lazy singleton


def _resolve_model_path(model_path: str | None) -> str:
    for cand in (model_path, os.environ.get("PHONIKUD_MODEL"), _DEFAULT_MODEL):
        if cand:
            p = Path(os.path.expanduser(cand))
            if p.is_file():
                return str(p)
    raise FileNotFoundError(
        "phonikud ONNX model not found. Set PHONIKUD_MODEL or place it at "
        f"{_DEFAULT_MODEL}. Download: https://huggingface.co/thewh1teagle/"
        "phonikud-onnx/resolve/main/phonikud-1.0.int8.onnx"
    )


def _get_model(model_path: str | None = None):
    global _model
    if _model is None:
        from phonikud_onnx import Phonikud  # heavy import; defer
        _model = Phonikud(_resolve_model_path(model_path))
    return _model


def has_niqqud(text: str) -> bool:
    return bool(_NIQQUD.search(text))


def letters(text: str) -> str:
    """Consonantal skeleton — what must never change across restoration."""
    return "".join(_LETTERS.findall(text))


def restore(text: str, *, model_path: str | None = None, strict: bool = True) -> str:
    """Add diacritics to `text`. Raises on skeleton drift when strict=True.

    Whitespace/letters are preserved; only diacritics (and phonikud's word-
    boundary '|' hints, which the G2P ignores) are added.
    """
    out = _get_model(model_path).add_diacritics(text)
    if strict and letters(out) != letters(text):
        raise ValueError(
            "niqqud restoration changed the consonantal skeleton (text drift):\n"
            f"  in : {text}\n  out: {out}"
        )
    return out


def maybe_restore(
    text: str,
    *,
    mode: str = "missing",
    min_niqqud_ratio: float = 0.15,
    model_path: str | None = None,
    strict: bool = True,
) -> tuple[str, bool]:
    """Policy wrapper. Returns (text_out, was_restored).

    mode:
      "off"     — never restore; return text unchanged.
      "missing" — restore only rows that look unvocalized (niqqud-per-letter
                  below `min_niqqud_ratio`). Leaves already-vocalized rows
                  (e.g. Nakdimon output on the automatic set) untouched, keeping
                  the stress convention consistent with the gold/stage-2 path.
      "force"   — always re-diacritize with phonikud (adds stress marks).
    """
    if mode == "off":
        return text, False
    if mode == "force":
        return restore(text, model_path=model_path, strict=strict), True
    if mode == "missing":
        nlet = len(letters(text))
        nniq = len(_NIQQUD.findall(text))
        if nlet == 0:
            return text, False
        if nniq / nlet < min_niqqud_ratio:
            return restore(text, model_path=model_path, strict=strict), True
        return text, False
    raise ValueError(f"unknown restore mode: {mode!r}")


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "שלום צליל אברהם, מה שלומך היום"
    print("in :", src)
    print("out:", restore(src))
