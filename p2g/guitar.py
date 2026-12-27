"""Fretboard geometry (§6.3.3). String numbering follows MusicXML: string 1 = highest (E4), 6 = lowest (E2)."""
from __future__ import annotations

import numpy as np

SCALE_LENGTH_MM = 650.0
NUM_STRINGS = 6
MAX_FRET = 24
# index 0 unused; STANDARD_TUNING[s] = open MIDI pitch of string s
STANDARD_TUNING = (None, 64, 59, 55, 50, 45, 40)
DROP_D_TUNING = (None, 64, 59, 55, 50, 45, 38)

_FRET_POS = SCALE_LENGTH_MM * (1.0 - 2.0 ** (-np.arange(MAX_FRET + 13) / 12.0))


def fret_mm(n: int | np.ndarray) -> float | np.ndarray:
    """Distance from nut to fret n: d(n) = L (1 - 2^(-n/12))."""
    return _FRET_POS[n]


def span_mm(lo: int, hi: int) -> float:
    return float(_FRET_POS[hi] - _FRET_POS[lo])


def pitch_of(string: int, fret: int, tuning=STANDARD_TUNING, capo: int = 0) -> int:
    return tuning[string] + capo + fret


def positions_for_pitch(pitch: int, tuning=STANDARD_TUNING, capo: int = 0, max_fret: int = MAX_FRET):
    """All (string, fret) with fret relative to capo."""
    out = []
    for s in range(1, NUM_STRINGS + 1):
        f = pitch - tuning[s] - capo
        if 0 <= f and f + capo <= max_fret:
            out.append((s, f))
    return out
