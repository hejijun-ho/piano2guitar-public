"""Piano reduction: what a beginner keeps when playing from a piano score they cannot fully play (12-25).

Idea (user): a beginner who plays a piano score badly is still recognisable as the same song, so (1) reduce the piano
first, (2) extract melody / chords from the reduced piano, (3) arrange; in GRPO the prompt comes from the reduced
piano while the reward is still computed against the ORIGINAL piano's content.

Levels (pitch never changes; design choices, NOT tuned - compared in scripts/reduce_extract.py):
  none   original notes
  outer  per onset (1/12-beat grid) keep only the highest and the lowest note: drops inner chord voices and doublings
         ("melody on top, bass at the bottom" - the two lines a beginner reads first)
  beg    outer, but the low line only on beats (integer beat positions) and the top line only notes that are the
         highest sounding note at their onset; notes shorter than a 16th (.25 beat) that are not the top note dropped
  sparse beg, with the low line only on beat 1 and 3 of a 4/4 bar and the top line merged to an 8th grid (first note
         of each 8th kept)
"""
from __future__ import annotations

from .score import PNote

LEVELS = ("none", "outer", "beg", "sparse")


def _key(t: float) -> int:
    return round(t * 12)


def reduce_notes(notes: list[PNote], level: str = "beg", bars=None) -> list[PNote]:
    if level == "none" or not notes:
        return list(notes)
    by_on: dict[int, list[PNote]] = {}
    for n in notes:
        by_on.setdefault(_key(n.onset), []).append(n)
    top, low = [], []
    for k in sorted(by_on):
        g = sorted(by_on[k], key=lambda n: n.pitch)
        top.append(g[-1])
        if len(g) > 1:
            low.append(g[0])
    if level == "outer":
        return sorted(top + low, key=lambda n: (n.onset, n.pitch))
    # beg / sparse: the top line keeps short notes only when nothing louder is above them (they are the tune);
    # a top note shorter than a 16th that sounds under a still-held higher note is an inner figure -> dropped
    keep_top = []
    for n in top:
        under = any(m.onset < n.onset - 1e-6 and m.onset + m.dur > n.onset + 1e-6 and m.pitch > n.pitch for m in keep_top[-4:])
        if under and n.dur < 0.25:
            continue
        keep_top.append(n)
    starts = [b.start for b in bars] if bars else None

    def beat_pos(t):  # beat index within its bar
        if not starts:
            return t % 4
        i = max(j for j, s in enumerate(starts) if s <= t + 1e-6) if starts[0] <= t + 1e-6 else 0
        return t - starts[i]

    on_beat = lambda t: abs(t - round(t)) < 1e-3  # noqa: E731
    if level == "beg":
        keep_low = [n for n in low if on_beat(n.onset)]
        return sorted(keep_top + keep_low, key=lambda n: (n.onset, n.pitch))
    if level == "sparse":
        keep_low = [n for n in low if on_beat(n.onset) and round(beat_pos(n.onset)) in (0, 2)]
        seen, tl = set(), []
        for n in keep_top:
            e = int(n.onset * 2 + 1e-6)  # 8th-note slot
            if e in seen:
                continue
            seen.add(e)
            tl.append(PNote(e / 2, max(n.dur, 0.5), n.pitch))
        return sorted(tl + keep_low, key=lambda n: (n.onset, n.pitch))
    raise ValueError(level)
