#!/usr/bin/env python3
"""
hebrew_g2p.py — Hebrew grapheme-to-phoneme for Kokoro-82M
=========================================================
Single source of truth for Hebrew phonemization, used IDENTICALLY by both
dataset preparation (training) and inference. Consistency between the two is
critical: the model only learns the phoneme distribution it was trained on.

Backend: **phonikud** (https://github.com/thewh1teagle/phonikud), a rule-based
FST that converts VOCALIZED (niqqud) Hebrew directly to IPA. This is the right
tool because:
  * It consumes niqqud (vowel diacritics) — SASPEECH is already vocalized, so we
    keep the vowel information instead of discarding it.
  * Its IPA inventory (a e i o u; b v d h z χ t j k l m n s f p ts tʃ w ʔ ɡ ʁ ʃ
    ʒ dʒ; stress ˈ) maps cleanly into Kokoro's 178-token vocab.

(espeak-ng's Hebrew voice was rejected: niqqud makes it fall back to English and
spell out letter-names, and without niqqud it drops vowels entirely.)

Pipeline:
  vocalized Hebrew text  --phonikud.phonemize-->  IPA  --normalize_to_kokoro-->
  phonemes restricted to Kokoro's 178-token vocab.
"""
from __future__ import annotations

import os
import re
import sys
from collections import Counter

# ── Locate Kokoro's vocab (single source of truth = StyleTTS2/kokoro_symbols.py)
_DEFAULT_STYLETTS2 = "/mnt/c/Users/avris/kokoro-82-heb/recipe/StyleTTS2"
STYLETTS2_DIR = os.environ.get("STYLETTS2_DIR", _DEFAULT_STYLETTS2)
if STYLETTS2_DIR and STYLETTS2_DIR not in sys.path:
    sys.path.insert(0, STYLETTS2_DIR)

try:
    from kokoro_symbols import dicts as KOKORO_DICTS  # type: ignore
    VALID_SYMBOLS = set(KOKORO_DICTS.keys())
except Exception:  # pragma: no cover
    VALID_SYMBOLS = set(
        " ;:,.!?\"()" "—…“”"
        "abcdefhijklmnopqrstuvwxyz"
        "ɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔ"
        "ˈˌːʰʲ̃" "ʣʥʦʨ"
    )

# Niqqud / Hebrew-point range — used to detect whether text is vocalized.
_NIQQUD_RE = re.compile(r"[֑-ׇ]")

# Characters to delete before mapping (tie bars, zero-width joiners, BOM).
_STRIP_CHARS = {"͡", "͜", "​", "‌", "‍", "﻿", "_"}

# phonikud IPA -> Kokoro vocab fixups. phonikud already emits ɡ/ʁ/χ/ʃ/ʒ and
# affricates as multi-char (ts, tʃ, dʒ — all components in-vocab), so this is a
# tiny safety net rather than a real remapping.
_FIXUPS = {
    "g": "ɡ",   # ASCII g -> IPA script g (Kokoro idx 92), just in case
    "ɫ": "l",
    "ˑ": "ː",
}

_MULTISPACE_RE = re.compile(r"[ ]{2,}")

# Thousands-separator commas inside numbers break phonikud's number expansion
# ("2,000" -> decimal.ConversionSyntax). Strip the comma between digits.
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def has_niqqud(text: str) -> bool:
    return bool(_NIQQUD_RE.search(text))


def preprocess_text(text: str) -> str:
    """Text-level fixups applied before phonikud (train + inference, identical)."""
    return _NUM_COMMA_RE.sub("", text)


def normalize_to_kokoro(ph: str) -> tuple[str, Counter]:
    """Map IPA to Kokoro's 178-token vocab.

    Returns (clean_phonemes, dropped_counter). dropped_counter records chars
    not in the vocab with no fixup (StyleTTS2's TextCleaner drops these
    silently, so we surface them).
    """
    out = []
    dropped: Counter = Counter()
    for ch in ph:
        if ch in _STRIP_CHARS:
            continue
        if ch in _FIXUPS:
            repl = _FIXUPS[ch]
            if repl:
                out.append(repl)
            continue
        if ch in VALID_SYMBOLS:
            out.append(ch)
            continue
        dropped[ch] += 1
    clean = _MULTISPACE_RE.sub(" ", "".join(out)).strip()
    return clean, dropped


# ── phonikud backend (lazy singleton) ────────────────────────────────────────
_PHONEMIZE = None


def _get_phonemize():
    global _PHONEMIZE
    if _PHONEMIZE is None:
        from phonikud import phonemize as _p
        _PHONEMIZE = _p
    return _PHONEMIZE


def phonemize_hebrew(text: str) -> tuple[str, Counter]:
    """Vocalized Hebrew text -> Kokoro-vocab phoneme string.

    Returns (phonemes, dropped_counter). Text should be vocalized (niqqud);
    unvocalized text will phonemize with missing/guessed vowels.
    """
    raw = _get_phonemize()(preprocess_text(text))
    return normalize_to_kokoro(raw)


if __name__ == "__main__":
    samples = [
        "שָׁלוֹם, צְלִיל אַבְרָהָם.",
        "לְגַמְרֵי, מַדְהִים, לֹא?",
        "הַצַּדִּיק וְהַחֲצוֹצְרָה צִלְצְלוּ.",
    ]
    print(f"Valid vocab size: {len(VALID_SYMBOLS)}")
    agg: Counter = Counter()
    for s in samples:
        ph, dropped = phonemize_hebrew(s)
        agg.update(dropped)
        print(f"\nTEXT : {s}\nPHON : {ph}")
        if dropped:
            print(f"DROP : {dict(dropped)}")
    print(f"\nAggregate dropped chars: {dict(agg) or 'none'}")
