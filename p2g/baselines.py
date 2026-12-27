"""Rule-based baselines (§8.1).
B1: melody (skyline) + lowest note per chord region, octave-folded into guitar range, optimal-path fingering.
B2: B1 + Fretwork chord-shape lookup at chord changes (shape strings below the melody string).
Both choose, per onset group, one candidate note-set by DP with the same fretboard physics as the rewards."""
from __future__ import annotations

import itertools
import json

from .content import chord_of
from .guitar import STANDARD_TUNING, fret_mm, positions_for_pitch
from .rewards.fingering import default_profile
from .score import Tab, TabNote
from .splits import DATA

PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
      "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
FW_QUAL = {"major": "maj", "m": "min", "7": "dom7", "maj7": "maj7", "m7": "min7", "sus2": "sus2", "sus4": "sus4",
           "dim": "dim", "m7b5": "hdim7", "dim7": "dim7", "aug": "aug"}
_SHAPES = None


def fretwork_shapes():
    """(root_pc, qual) -> list of {string: fret}."""
    global _SHAPES
    if _SHAPES is None:
        _SHAPES = {}
        for ch in json.load(open(f"{DATA}/fretwork/chords.json")):
            q = FW_QUAL.get(ch["quality"])
            if q is None or ch["root"] not in PC:
                continue
            for sh in ch["shapes"]:
                _SHAPES.setdefault((PC[ch["root"]], q), []).append(
                    {6 - i: f for i, f in enumerate(sh["frets"]) if f is not None})
    return _SHAPES


def fold(p, lo, hi):
    while p < lo:
        p += 12
    while p >= hi:
        p -= 12
    return p


def reduce_b1(x):
    """-> list of (onset, dur, pitch, role) with role in {mel, bass}."""
    c = x["content"]
    mel = c.melody
    if mel:
        ks = range(-3, 2)
        k = min(ks, key=lambda k: sum(not (52 <= m.pitch + 12 * k <= 83) for m in mel))
    else:
        k = 0
    events = [(m.onset, m.dur, m.pitch + 12 * k, "mel") for m in mel]
    notes = x["notes"]
    for a, b, ch in c.segments():
        sounding = [n for n in notes if n.onset <= a + 1e-6 < n.onset + n.dur] or \
                   [n for n in notes if a - 1e-6 <= n.onset < b - 1e-6]
        if sounding:
            bp = min(n.pitch for n in sounding)
        elif ch:
            bp = chord_of(ch)[0] + 48
        else:
            continue
        events.append((a, b - a, fold(bp, 40, 52), "bass"))
    return events, k


def _assignments(pitches, hp, capo=0, tuning=STANDARD_TUNING):
    """All string/fret assignments for a set of pitches (distinct strings)."""
    opts = [positions_for_pitch(p, tuning, capo, hp.max_fret) for p in pitches]
    out = []
    for combo in itertools.product(*opts):
        strings = [s for s, _ in combo]
        if len(set(strings)) < len(strings):
            continue
        frs = [f for _, f in combo if f > 0]
        if frs and fret_mm(max(frs)) - fret_mm(min(frs)) > hp.s_max:
            continue
        out.append(combo)
    return out


def _cand_cost(combo, hp, low_bias=0.01):
    frs = [f for _, f in combo if f > 0]
    if not frs:
        return 0.0, None
    span = fret_mm(max(frs)) - fret_mm(min(frs))
    sc = 0.0 if span <= hp.s_comf else (span - hp.s_comf) / (hp.s_max - hp.s_comf)
    return sc + low_bias * min(frs), min(frs)


def refinger(tab: Tab, low_bias: float = 0.05) -> Tab:
    """Pitch-preserving re-fingering along the easiest low-position path (same DP/physics as B1)."""
    hp = default_profile()
    by_on: dict[float, list] = {}
    for n in tab.notes:
        by_on.setdefault(n.onset, []).append(n)
    groups = []
    for on in sorted(by_on):
        ns = sorted(by_on[on], key=lambda n: n.pitch)
        cands = [([(s, f, n.pitch, n.dur) for (s, f), n in zip(combo, ns)], 0.0)
                 for combo in _assignments([n.pitch for n in ns], hp, tab.capo, tab.tuning)[:40]]
        groups.append((on, cands or [([(n.string, n.fret, n.pitch, n.dur) for n in ns], 0.0)]))
    chosen = fingering_dp(groups, tab.tempo, hp, low_bias)
    notes = [TabNote(on, d, s, f, p) for on, ns in chosen for s, f, p, d in ns]
    notes.sort(key=lambda n: (n.onset, -n.string))
    return Tab(notes, tab.bars, tab.tuning, tab.capo, tab.tempo)


def fingering_dp(groups, tempo, hp=None, low_bias=0.01):
    """groups: list of (onset, [candidate]) with candidate = (notes [(s,f,pitch,dur)], drop_penalty)."""
    hp = hp or default_profile()
    sec_q = 60.0 / tempo
    prev = [(0.0, None, [])]  # (cost, anchor_fret, chosen notes)
    prev_on = None
    for on, cands in groups:
        cur = []
        for notes, pen in cands:
            sc, anchor = _cand_cost([(s, f) for s, f, _, _ in notes], hp, low_bias)
            best = None
            for pc, pa, chosen in prev:
                tc = 0.0
                if anchor is not None and pa is not None and prev_on is not None:
                    dist = abs(fret_mm(anchor) - fret_mm(pa))
                    v = dist / max((on - prev_on) * sec_q, 1e-3)
                    tc = hp.move_cost * dist / 10 + (((v - hp.v_free) / hp.v_free) ** 2 if v > hp.v_free else 0)
                tot = pc + tc + sc + pen
                if best is None or tot < best[0]:
                    best = (tot, anchor if anchor is not None else pa, chosen)
            cur.append((best[0], best[1], best[2] + [(on, notes)]))
        cur.sort(key=lambda z: z[0])
        prev = cur[:40]  # beam over candidate states
        prev_on = on
    return prev[0][2]


def _plain_candidates(evs, hp):
    """evs: [(dur, pitch, role)] at one onset -> candidates, dropping bass then extra notes if needed."""
    cands = []
    subsets = [evs]
    if any(r == "bass" for _, _, r in evs):
        subsets.append([e for e in evs if e[2] != "bass"])
    for sub, pen in zip(subsets, (0.0, 0.5)):
        if not sub:
            continue
        sub = sorted(sub, key=lambda e: e[1])
        for combo in _assignments([p for _, p, _ in sub], hp)[:30]:
            cands.append(([(s, f, p, d) for (s, f), (d, p, _) in zip(combo, sub)], pen))
    if not cands:
        cands.append(([], 2.0))
    return cands


def arrange(x, use_shapes: bool = False) -> Tab:
    hp = default_profile()
    events, _ = reduce_b1(x)
    by_on: dict[float, list] = {}
    for on, d, p, r in events:
        by_on.setdefault(round(on * 12) / 12, []).append((d, p, r))
    seg_chord = {round(a * 12) / 12: (ch, b - a) for a, b, ch in x["content"].segments()}
    shapes = fretwork_shapes() if use_shapes else {}
    groups = []
    for on in sorted(by_on):
        evs = by_on[on]
        cands = _plain_candidates(evs, hp)
        if use_shapes and on in seg_chord and seg_chord[on][0]:
            ch, ln = seg_chord[on]
            root, q = chord_of(ch)
            mel = [e for e in evs if e[2] == "mel"]
            for sh in shapes.get((root, q), []):
                for ms, mf in (positions_for_pitch(mel[0][1], STANDARD_TUNING, 0, hp.max_fret) if mel else [(0, 0)]):
                    notes = [(s, f, STANDARD_TUNING[s] + f, ln) for s, f in sh.items() if s > ms]
                    if mel:
                        notes.append((ms, mf, mel[0][1], mel[0][0]))
                    frs = [f for s, f, _, _ in notes if f > 0]
                    if len(notes) < 3 or (frs and fret_mm(max(frs)) - fret_mm(min(frs)) > hp.s_max):
                        continue
                    cands.append((notes, -0.3))
        groups.append((on, cands))
    chosen = fingering_dp(groups, x["tempo"], hp)
    notes = []
    for on, ns in chosen:
        for s, f, p, d in ns:
            notes.append(TabNote(on, max(min(d, 4.0), 1 / 12), s, f, p))
    notes.sort(key=lambda n: (n.onset, -n.string))
    return Tab(notes, x["bars"], STANDARD_TUNING, 0, x["tempo"])


def baseline_ids(tok, x, use_shapes: bool):
    return tok.encode_target(arrange(x, use_shapes))
