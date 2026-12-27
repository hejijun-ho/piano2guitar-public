"""R_idiom (§6.3.5): open-string resonance + Fretwork shape prior (373 verified shapes)."""
from __future__ import annotations

import json
import os

from ..splits import DATA

_SHAPES = None


def load_shapes():
    """Fretwork frets arrays run low E -> high E (index 0 = string 6). Returns (open_shapes, movable_shapes)
    as lists of {string: fret}; movable ones are normalised so the lowest fretted fret is 0."""
    global _SHAPES
    if _SHAPES is None:
        path = f"{DATA}/fretwork/chords.json"
        open_s, mov = [], []
        if os.path.exists(path):
            for ch in json.load(open(path)):
                for sh in ch["shapes"]:
                    m = {6 - i: f for i, f in enumerate(sh["frets"]) if f is not None}
                    if any(f == 0 for f in m.values()):
                        open_s.append(m)
                    else:
                        lo = min(m.values())
                        mov.append({s: f - lo for s, f in m.items()})
        _SHAPES = (open_s, mov)
    return _SHAPES


def shape_match(group: dict[int, int]) -> bool:
    """group: {string: fret (relative to capo)} for >=3 simultaneous notes; subset match against a known shape."""
    open_s, mov = load_shapes()
    if any(f == 0 for f in group.values()):
        return any(all(s in sh and sh[s] == f for s, f in group.items()) for sh in open_s)
    lo = min(group.values())
    g = {s: f - lo for s, f in group.items()}
    for sh in mov:
        if all(s in sh for s in g):
            off = min(sh[s] for s in g)
            if all(sh[s] - off == f for s, f in g.items()):
                return True
    return False


def r_idiom(tab, w_open: float = 0.5) -> float:
    if not tab.notes:
        return 0.0
    opens = {tab.tuning[s] + tab.capo for s in range(1, 7)}
    cand = [n for n in tab.notes if n.pitch in opens]
    open_score = sum(n.fret == 0 for n in cand) / len(cand) if cand else 1.0
    groups: dict[float, dict] = {}
    for n in tab.notes:
        groups.setdefault(n.onset, {})[n.string] = n.fret
    big = [g for g in groups.values() if len(g) >= 3]
    shape_score = sum(shape_match(g) for g in big) / len(big) if big else 1.0
    return w_open * open_score + (1 - w_open) * shape_score
