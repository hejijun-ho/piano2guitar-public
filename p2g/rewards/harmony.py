"""R_harm (§6.3.2) overtone-weighted chord-tone coverage with chord-boundary DP alignment,
and R_tex (§6.3.4) texture floor (bass on root/inversion + 3rd present per chord region)."""
from __future__ import annotations

import numpy as np

from ..content import chord_tones

ROLE_W = {"root": 1.0, "3rd": 1.0, "7th": 0.6, "5th": 0.3, "ext": 0.4}
LAMBDA_NCT = 1.5  # tuned on GAPS val in E0 (plateau 1.5-2.0)
SHIFTS = (-0.5, 0.0, 0.5)


def _window_pcs(notes, a, b, t):
    """pitch classes (transposed back by t) of notes sounding in [a, b), and per-note pcs of onsets in window."""
    sounding, onsets = set(), []
    for n in notes:
        if n.onset < b - 1e-6 and n.onset + n.dur > a + 1e-6:
            sounding.add((n.pitch - t) % 12)
        if a - 1e-6 <= n.onset < b - 1e-6:
            onsets.append((n.pitch - t) % 12)
    return sounding, onsets


def _seg_score(chord, mel_pcs, notes, a, b, t, lam_nct):
    tones = chord_tones(chord)
    if not tones or b - a <= 1e-6:
        return None
    sounding, onsets = _window_pcs(notes, a, b, t)
    cov = sum(ROLE_W[r] for pc, r in tones.items() if pc in sounding) / sum(ROLE_W[r] for r in tones.values())
    nct = sum(1 for pc in onsets if pc not in tones and pc not in mel_pcs) / len(onsets) if onsets else 0.0
    return cov - lam_nct * nct


def r_harm(content, out_notes, t: int, lam_nct: float = LAMBDA_NCT, align: bool = True) -> float:
    """content = E(x) (source); out_notes = output pitch notes; t = transposition (out = src + t)."""
    segs = [s for s in content.segments()]
    if not segs:
        return 1.0
    mel = content.melody

    def mel_pcs(a, b):
        return {m.pitch % 12 for m in mel if a - 1e-6 <= m.onset < b - 1e-6}

    K = len(segs)
    shifts = SHIFTS if align else (0.0,)
    # boundary k (between seg k-1 and k) shift choice; seg score depends on (shift_k, shift_{k+1})
    starts = [s[0] for s in segs] + [segs[-1][1]]
    total_n = 0
    scores_cache = {}

    def seg_val(k, sa, sb):
        key = (k, sa, sb)
        if key not in scores_cache:
            a = starts[k] + (sa if k > 0 else 0.0)
            b = starts[k + 1] + (sb if k + 1 < K else 0.0)
            scores_cache[key] = _seg_score(segs[k][2], mel_pcs(starts[k], starts[k + 1]), out_notes, a, b, t, lam_nct)
        return scores_cache[key]

    # DP over boundaries: state = shift of left boundary of current segment
    dp = {0.0: 0.0}
    for k in range(K):
        nxt_shifts = shifts if k + 1 < K else (0.0,)
        ndp = {}
        for sb in nxt_shifts:
            best = -1e9
            for sa, v in dp.items():
                sv = seg_val(k, sa, sb)
                best = max(best, v + (sv if sv is not None else 0.0))
            ndp[sb] = best
        dp = ndp
        if chord_tones(segs[k][2]):
            total_n += 1
    if total_n == 0:
        return 1.0
    return float(np.clip(max(dp.values()) / total_n, -1.0, 1.0))


def r_tex(content, out_notes, t: int, per_bar: bool = False) -> float:
    """Each chord region needs a bass on the root (or the source bass if it is a chord tone) and the 3rd."""
    regions = []
    if per_bar:
        for b in content.bars:
            labs = [c for (s, _), c in zip(content.beats, content.chords) if b.start - 1e-6 <= s < b.start + b.length - 1e-6]
            labs = [c for c in labs if c]
            if labs:
                regions.append((b.start, b.start + b.length, max(set(labs), key=labs.count)))
    else:
        regions = [s for s in content.segments() if s[2]]
    if not regions:
        return 1.0
    src_bass = {round(s * 12): bp for (s, _), bp in zip(content.beats, content.bass)}
    score = 0.0
    for a, b, ch in regions:
        tones = chord_tones(ch)
        win = [n for n in out_notes if n.onset < b - 1e-6 and n.onset + n.dur > a + 1e-6]
        if not win:
            continue
        low = (min(n.pitch for n in win) - t) % 12
        ok_bass = {pc for pc, r in tones.items() if r == "root"}
        sb = src_bass.get(round(a * 12), -1)
        if sb >= 0 and sb % 12 in tones:
            ok_bass.add(sb % 12)
        pcs = {(n.pitch - t) % 12 for n in win}
        third = [pc for pc, r in tones.items() if r == "3rd"] or [pc for pc, r in tones.items() if r == "ext"]
        miss_bass = low not in ok_bass
        miss_3rd = bool(third) and not any(pc in pcs for pc in third)
        score += 1.0 - 0.5 * miss_bass - 0.5 * miss_3rd
    return score / len(regions)
