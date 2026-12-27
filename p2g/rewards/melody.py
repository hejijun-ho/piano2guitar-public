"""R_mel (§6.3.1): monotonic alignment (DTW-like DP) + enumeration oracle over 12 transpositions.

Match: same pitch class under transposition t, |onset diff| <= tau_on, cost grows with onset diff.
Skip source note: cost = its importance (long / strong-beat notes are expensive to drop).
Skip output note: small cost. Octave: consistent global octave shift is free; changing the octave offset
between consecutive matches costs lambda_oct (DP carries the last octave offset as state).
R_mel = 1 - min_t C*(t) / C_skip_all.
"""
from __future__ import annotations

import numba
import numpy as np

TAU_ON = 0.5        # quarter notes
SKIP_OUT = 0.1
LAMBDA_OCT = 0.5
MATCH_ON_W = 0.5
N_OCT = 9           # octave offsets -4..4
INF = 1e9


def importance(mel, bars) -> np.ndarray:
    """0.5 base + duration (capped at 1 quarter) + beat / downbeat strength."""
    downbeats = {round(b.start * 12) for b in bars}
    w = np.empty(len(mel), np.float64)
    for i, m in enumerate(mel):
        x = 0.5 + 0.5 * min(m.dur, 1.0)
        on = round(m.onset * 12)
        if on % 12 == 0:
            x += 0.25
        if on in downbeats:
            x += 0.25
        w[i] = x
    return w


@numba.njit(cache=True)
def _align(sp, so, sw, op, oo, t, tau_on, skip_out, lam_oct, match_w):
    n, m = sp.shape[0], op.shape[0]
    # D[i, j, k]: min cost after consuming i source, j output notes, last octave offset k (N_OCT = "none yet")
    D = np.full((n + 1, m + 1, N_OCT + 1), INF)
    D[0, 0, N_OCT] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            for k in range(N_OCT + 1):
                c = D[i, j, k]
                if c >= INF:
                    continue
                if i < n and c + sw[i] < D[i + 1, j, k]:
                    D[i + 1, j, k] = c + sw[i]
                if j < m and c + skip_out < D[i, j + 1, k]:
                    D[i, j + 1, k] = c + skip_out
                if i < n and j < m:
                    diff = op[j] - sp[i] - t
                    if diff % 12 == 0:
                        dt = abs(oo[j] - so[i])
                        if dt <= tau_on:
                            oc = diff // 12 + 4
                            if 0 <= oc < N_OCT:
                                cc = c + sw[i] * match_w * dt / tau_on
                                if k != N_OCT and k != oc:
                                    cc += lam_oct * sw[i]
                                if cc < D[i + 1, j + 1, oc]:
                                    D[i + 1, j + 1, oc] = cc
    return D[n, m].min()


def r_mel(src_mel, src_w, out_mel, ts=range(12), tau_on=TAU_ON) -> tuple[float, int]:
    """Returns (R_mel, best transposition t* such that out ≈ src + t)."""
    if len(src_mel) == 0:
        return 1.0, 0
    c_all = float(src_w.sum())
    if len(out_mel) == 0:
        return 0.0, 0
    sp = np.array([x.pitch for x in src_mel], np.int64)
    so = np.array([x.onset for x in src_mel], np.float64)
    op = np.array([x.pitch for x in out_mel], np.int64)
    oo = np.array([x.onset for x in out_mel], np.float64)
    best, bt = INF, 0
    for t in ts:
        c = _align(sp, so, src_w, op, oo, t, tau_on, SKIP_OUT, LAMBDA_OCT, MATCH_ON_W)
        if c < best:
            best, bt = c, t
    return float(np.clip(1.0 - best / c_all, 0.0, 1.0)), bt


def melody_f1_strict(src_mel, out_mel, t: int | None = None) -> tuple[float, int]:
    """Eval metric MA: note-level F1 on (pitch class, exact onset) under best global transposition."""
    if not src_mel or not out_mel:
        return 0.0, 0
    a = [(round(x.onset * 12), x.pitch % 12) for x in src_mel]
    best, bt = -1.0, 0
    for tt in ([t] if t is not None else range(12)):
        b = {(round(x.onset * 12), (x.pitch - tt) % 12) for x in out_mel}
        tp = sum(1 for k in set(a) if k in b)
        p, r = tp / len(b), tp / len(set(a))
        f = 2 * p * r / (p + r) if tp else 0.0
        if f > best:
            best, bt = f, tt
    return best, bt


def melody_f1_cover(src_mel, out_mel, t: int | None = None) -> tuple[float, int]:
    """Like melody_f1_strict, but precision only counts output top notes at source-melody onsets: every melody note
    must be the top voice, while accompaniment between melody notes (rests, held notes) is not an error. Used when the
    input melody is a true (sparse) melody rather than the piano skyline."""
    if not src_mel or not out_mel:
        return 0.0, 0
    a = {(round(x.onset * 12), x.pitch % 12) for x in src_mel}
    on = {k[0] for k in a}
    best, bt = -1.0, 0
    for tt in ([t] if t is not None else range(12)):
        b = {(round(x.onset * 12), (x.pitch - tt) % 12) for x in out_mel if round(x.onset * 12) in on}
        tp = len(a & b)
        f = 2 * tp / (len(a) + len(b)) if tp else 0.0
        if f > best:
            best, bt = f, tt
    return best, bt


def octave_drift(src_mel, out_mel, t: int) -> int:
    """Number of octave-offset changes between consecutive matched (exact onset, same pc) melody notes."""
    om = {round(x.onset * 12): x.pitch for x in out_mel}
    prev, changes = None, 0
    for x in src_mel:
        o = om.get(round(x.onset * 12))
        if o is None or (o - x.pitch - t) % 12:
            continue
        oc = (o - x.pitch - t) // 12
        if prev is not None and oc != prev:
            changes += 1
        prev = oc
    return changes
