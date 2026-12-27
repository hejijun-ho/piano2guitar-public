"""Shared score containers. All times are in quarter notes (q)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .guitar import STANDARD_TUNING

GRID = 12  # positions per quarter note (handles 16ths and 8th/16th triplets)


def snap(x: float) -> float:
    return round(x * GRID) / GRID


@dataclass(slots=True)
class TabNote:
    onset: float
    dur: float
    string: int  # 1 = high E
    fret: int    # relative to capo
    pitch: int


@dataclass(slots=True)
class Bar:
    start: float
    length: float
    num: int
    den: int


@dataclass
class Tab:
    notes: list[TabNote]
    bars: list[Bar]
    tuning: tuple = STANDARD_TUNING
    capo: int = 0
    tempo: float = 100.0  # quarter-note BPM
    meta: dict = field(default_factory=dict)


@dataclass(slots=True)
class PNote:
    onset: float
    dur: float
    pitch: int


@dataclass
class PianoScore:
    notes: list[PNote]
    bars: list[Bar]
    tempo: float = 100.0
    chords: list = field(default_factory=list)  # (onset_q, root_pc, quality) ground truth labels
    melody_track: list[PNote] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def notes_in_window(notes, start: float, end: float):
    return [n for n in notes if start - 1e-6 <= n.onset < end - 1e-6]


def slice_bars(bars: list[Bar], i0: int, i1: int) -> list[Bar]:
    base = bars[i0].start
    return [Bar(b.start - base, b.length, b.num, b.den) for b in bars[i0:i1]]
