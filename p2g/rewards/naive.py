"""Naive reward variants used as controls in E0 / RD1-RD3."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fingering import HandProfile, default_profile, time_points


def r_mel_positional(src, w, out, ts=range(12)):
    """i-th source note vs i-th output note."""
    if len(src) == 0:
        return 1.0, 0
    best, bt = -1.0, 0
    for t in ts:
        got = sum(w[i] for i in range(min(len(src), len(out)))
                  if (out[i].pitch - src[i].pitch - t) % 12 == 0 and abs(out[i].onset - src[i].onset) <= 0.5)
        if got > best:
            best, bt = got, t
    return float(best / w.sum()), bt


def r_mel_hungarian(src, w, out, ts=range(12)):
    """Order-free bipartite matching on pitch class (Perception-R1 style)."""
    if len(src) == 0:
        return 1.0, 0
    if len(out) == 0:
        return 0.0, 0
    sp = np.array([x.pitch for x in src])
    op = np.array([x.pitch for x in out])
    best, bt = -1.0, 0
    for t in ts:
        ok = ((op[None] - sp[:, None] - t) % 12 == 0)
        gain = ok * w[:, None]
        r, c = linear_sum_assignment(-gain)
        got = gain[r, c].sum()
        if got > best:
            best, bt = got, t
    return float(best / w.sum()), bt


def r_play_local(tab, hp: HandProfile | None = None, fret_count: bool = False, max_frets: int = 4) -> float:
    """Fraction of time points that are individually playable (no hand-movement model).
    fret_count=True measures span in frets instead of mm (RD3)."""
    from ..guitar import fret_mm
    hp = hp or default_profile()
    tps = time_points(tab)
    if not tps:
        return 0.0
    ok = 0
    for _, g in tps:
        fr = [f for _, f, op in g if not op]
        if not fr:
            ok += 1
            continue
        if fret_count:
            good = max(fr) - min(fr) + 1 <= max_frets and len(fr) <= 4 + (len(fr) - len(set(fr)))
        else:
            good = fret_mm(max(fr)) - fret_mm(min(fr)) <= hp.s_max and len(set(fr)) <= hp.fingers
        ok += good and max(fr) <= hp.max_fret
    return ok / len(tps)
