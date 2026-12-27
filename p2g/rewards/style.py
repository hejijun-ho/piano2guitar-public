"""R_style (v2 iteration): keep the texture inside the range of real guitar tabs.
Per idiom feature (the same 7 as the idiom-distance metric), score 1 inside the GAPS-train [p10, p90] band and
decay linearly to 0 at one band-width outside. Flat inside the band, so it does not pull samples to the mode."""
import json
import os

import numpy as np

_BANDS = os.path.join(os.path.dirname(__file__), "style_bands.json")
_cache = None


def idiom_features(tab) -> dict:
    groups: dict[float, int] = {}
    for n in tab.notes:
        groups[n.onset] = groups.get(n.onset, 0) + 1
    total_q = sum(b.length for b in tab.bars)
    pitches = [n.pitch for n in tab.notes]
    return {"f_mean_fret": float(np.mean([n.fret + tab.capo for n in tab.notes])),
            "f_poly": len(tab.notes) / max(len(groups), 1),
            "f_open": float(np.mean([n.fret == 0 for n in tab.notes])),
            "f_density": len(tab.notes) / max(total_q, 1e-6),
            "f_chord_frac": float(np.mean([g >= 3 for g in groups.values()])),
            "f_bass_frac": float(np.mean([n.string >= 5 for n in tab.notes])),
            "f_range": float(max(pitches) - min(pitches))}


def bands() -> dict:
    global _cache
    if _cache is None:
        _cache = json.load(open(_BANDS))
    return _cache


def r_style(tab, feats: dict | None = None) -> float:
    if not tab.notes:
        return 0.0
    f = feats or idiom_features(tab)
    sc = []
    for k, (lo, hi) in bands()["bands"].items():
        w = max(hi - lo, 1e-6)
        d = max(lo - f[k], f[k] - hi, 0.0)
        sc.append(max(0.0, 1.0 - d / w))
    return float(np.mean(sc))


def match_rewards(feats: list[dict], alpha: float = 0.5, level: str | None = None) -> np.ndarray:
    """Batch-level distribution matching (GAIL-like, non-parametric discriminator). Per feature and sample,
    r = min(1, p_ref(bin) / p_batch(bin)); the batch mean of r equals the histogram overlap with real tabs
    (1 - idiom distance for that feature), so samples in over-represented bins are pushed toward rarer ones."""
    if not feats:
        return np.zeros(0)
    H = bands()["hist_level"][level] if level else bands()["hist"]  # level: GAPS tabs of that difficulty
    out = np.zeros(len(feats))
    for k, h in H.items():
        edges, p_ref = np.array(h["edges"]), np.array(h["p"])
        v = np.clip([f[k] for f in feats], edges[0], edges[-1] - 1e-9)
        b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(p_ref) - 1)
        cnt = np.bincount(b, minlength=len(p_ref)) + alpha
        p_b = cnt / cnt.sum()
        out += np.minimum(1.0, p_ref[b] / p_b[b])
    return out / len(H)


def diff_measures(tab):
    """Difficulty measures from other papers (Song2Guitar a_move/a_string, Fretting-Transformer), density, our D."""
    import numpy as np
    from . import fingering as F
    by = {}
    for n in tab.notes:
        by.setdefault(n.onset, []).append(n)
    ons = sorted(by)
    anchors = []
    fingers = []
    for o in ons:
        fr = [n.fret + tab.capo for n in by[o] if n.fret > 0]
        fingers.append(len(fr))
        if fr:
            anchors.append(min(fr))
    a_move = float(np.mean(np.abs(np.diff(anchors)))) if len(anchors) > 1 else 0.0
    seq = sorted(tab.notes, key=lambda n: (n.onset, -n.string))
    ft = []
    for a, b in zip(seq, seq[1:]):
        p, q = a.fret + tab.capo, b.fret + tab.capo
        df = q - p
        st = 0.5 * abs(df) if df > 0 else 0.75 * abs(df)
        ft.append(st + 0.25 * (p + q) + (0.25 if abs(b.string - a.string) <= 1 else 0.5))
    total_q = sum(b.length for b in tab.bars)
    return {"D": F.difficulty(F.viterbi(tab)), "a_move": a_move, "a_string": float(np.mean(fingers)),
            "ft_diff": float(np.mean(ft)) if ft else 0.0, "density": len(tab.notes) / max(total_q, 1e-6)}
