"""Content Extractor E (§3.3): melody (skyline) + per-beat chord labels. Deterministic, shared by tab/piano/output."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .score import Bar, PNote

QUALITIES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10),
    "dim7": (0, 3, 6, 9), "hdim7": (0, 3, 6, 10), "sus2": (0, 2, 7), "sus4": (0, 5, 7),
}
QUAL_NAMES = list(QUALITIES)
QUAL_PRIOR = {"maj": 0.04, "min": 0.03, "dom7": 0.0, "min7": 0.0, "maj7": -0.01, "sus4": -0.03, "sus2": -0.04,
              "dim": -0.03, "aug": -0.06, "dim7": -0.04, "hdim7": -0.03}
# chord index 0 = N, then root*len(QUAL)+q+1
N_CHORDS = 12 * len(QUAL_NAMES) + 1
PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def chord_index(root: int | None, qual: str) -> int:
    if root is None or qual == "N":
        return 0
    return 1 + root * len(QUAL_NAMES) + QUAL_NAMES.index(qual)


def chord_of(idx: int) -> tuple[int | None, str]:
    if idx == 0:
        return None, "N"
    idx -= 1
    return idx // len(QUAL_NAMES), QUAL_NAMES[idx % len(QUAL_NAMES)]


def chord_tones(idx: int) -> dict[int, str]:
    """pc -> role (root/3rd/5th/7th/ext)."""
    root, q = chord_of(idx)
    if root is None:
        return {}
    roles = {}
    for iv in QUALITIES[q]:
        role = {0: "root", 3: "3rd", 4: "3rd", 6: "5th", 7: "5th", 8: "5th", 9: "7th", 10: "7th", 11: "7th",
                2: "ext", 5: "ext"}[iv]
        roles[(root + iv) % 12] = role
    return roles


def chord_name(idx: int) -> str:
    r, q = chord_of(idx)
    return "N" if r is None else f"{PC_NAMES[r]}:{q}"


def _template_matrix():
    M = np.zeros((N_CHORDS, 12), np.float32)
    prior = np.zeros(N_CHORDS, np.float32)
    root_of = np.full(N_CHORDS, -1)
    for r in range(12):
        for q in QUAL_NAMES:
            i = chord_index(r, q)
            for iv in QUALITIES[q]:
                M[i, (r + iv) % 12] = 1
            prior[i] = QUAL_PRIOR[q]
            root_of[i] = r
    return M, prior, root_of


_M, _PRIOR, _ROOT = _template_matrix()


@dataclass
class EParams:
    alpha: float = 0.6     # penalty for non-chord pitch mass
    mu: float = 0.25       # penalty per missing template tone (fraction)
    gamma: float = 0.15    # bonus when bass == root
    theta: float = 0.05    # presence threshold (fraction of beat mass)
    tau: float = 0.12      # chord-change penalty (Viterbi smoothing)
    melody_w: float = 0.5  # weight of melody notes in harmony histogram


@dataclass
class Content:
    melody: list[PNote]
    beats: list[tuple[float, float]]          # (start, length)
    chords: list[int]                         # chord index per beat
    bars: list[Bar]
    bass: list[int] = field(default_factory=list)  # lowest sounding pitch per beat (-1 = none), for R_tex

    def segments(self):
        """Merge consecutive equal beat labels -> (start, end, chord_idx)."""
        segs = []
        for (s, ln), c in zip(self.beats, self.chords):
            if segs and segs[-1][2] == c and abs(segs[-1][1] - s) < 1e-6:
                segs[-1][1] = s + ln
            else:
                segs.append([s, s + ln, c])
        return [tuple(x) for x in segs]


def beat_grid(bars: list[Bar]) -> list[tuple[float, float]]:
    beats = []
    for b in bars:
        if b.den == 8 and b.num % 3 == 0:
            bl = 1.5
        elif b.den == 8:
            bl = 0.5
        else:
            bl = 4.0 / b.den
        t = 0.0
        while t < b.length - 1e-6:
            beats.append((b.start + t, min(bl, b.length - t)))
            t += bl
    return beats


def skyline(notes: list[PNote]) -> list[PNote]:
    """Highest sounding voice: a new onset becomes melody unless it lies under a still-sounding melody note."""
    by_onset: dict[float, PNote] = {}
    for n in notes:
        if n.onset not in by_onset or n.pitch > by_onset[n.onset].pitch:
            by_onset[n.onset] = n
    mel: list[PNote] = []
    for t in sorted(by_onset):
        h = by_onset[t]
        if mel:
            m = mel[-1]
            sounding = m.onset + m.dur > t + 1e-6
            if sounding and h.pitch < m.pitch:
                continue
            if sounding:
                m.dur = t - m.onset
        mel.append(PNote(h.onset, h.dur, h.pitch))
    return mel


_DEFAULT_P = None


def default_params() -> EParams:
    global _DEFAULT_P
    if _DEFAULT_P is None:
        import json
        import os
        path = os.path.join(os.path.dirname(__file__), "../configs/eparams.json")
        _DEFAULT_P = EParams(**json.load(open(path))) if os.path.exists(path) else EParams()
    return _DEFAULT_P


def extract(notes: list[PNote], bars: list[Bar], p: EParams | None = None,
            melody: list[PNote] | None = None) -> Content:
    """melody: optional externally chosen melody (e.g. the learned extractor, p2g/melody_model.py) instead of the
    skyline; chord estimation then down-weights those notes instead."""
    p = p or default_params()
    beats = beat_grid(bars)
    mel = skyline(notes) if melody is None else list(melody)
    if not beats:
        return Content(mel, [], [], bars)
    starts = np.array([b[0] for b in beats])
    ends = starts + np.array([b[1] for b in beats])
    H = np.zeros((len(beats), 12), np.float32)
    bass = np.full(len(beats), 999)
    mel_keys = {(m.onset, m.pitch) for m in mel}
    if notes:
        on = np.array([n.onset for n in notes])
        off = on + np.array([n.dur for n in notes])
        pcs = np.array([n.pitch % 12 for n in notes])
        pit = np.array([n.pitch for n in notes])
        w = np.array([p.melody_w if (n.onset, n.pitch) in mel_keys else 1.0 for n in notes], np.float32)
        ov = np.clip(np.minimum(off[None], ends[:, None]) - np.maximum(on[None], starts[:, None]), 0, None)
        ov = np.where(ov > 0, np.maximum(ov, 1 / 12), 0)  # (beats, notes)
        for k in range(12):
            H[:, k] = (ov[:, pcs == k] * w[pcs == k]).sum(1)
        sounding = ov > 0
        bass = np.where(sounding.any(1), np.where(sounding, pit[None], 999).min(1), 999)
    labels = decode_chords(H, bass, p)
    return Content(mel, beats, labels, bars, [int(b) if b < 999 else -1 for b in bass])


def chord_scores(H: np.ndarray, bass: np.ndarray, p: EParams) -> np.ndarray:
    tot = H.sum(1, keepdims=True)
    h = H / np.maximum(tot, 1e-9)
    inside = h @ _M.T                                    # (B, C)
    present = (h > p.theta).astype(np.float32)
    missing = (_M.sum(1)[None] - present @ _M.T) / _M.sum(1).clip(1)[None]
    s = inside - p.alpha * (1 - inside) - p.mu * missing + _PRIOR[None]
    bass_pc = np.where(bass < 999, bass % 12, -1)
    s += p.gamma * (_ROOT[None] == bass_pc[:, None])
    s[:, 0] = np.where(tot[:, 0] > 0, -1e3, 1e3)        # N only when silent
    return s


def decode_chords(H: np.ndarray, bass: np.ndarray, p: EParams) -> list[int]:
    S = chord_scores(H, bass, p)
    B, C = S.shape
    silent = H.sum(1) <= 0
    # silent beats inherit neighbouring chord (sustained harmony), else N
    S[silent] = 0.0
    S[silent, 0] = -0.01
    dp = S[0].copy()
    bp = np.zeros((B, C), np.int32)
    for t in range(1, B):
        best = dp.argmax()
        stay = dp
        move = dp[best] - p.tau
        bp[t] = np.where(stay >= move, np.arange(C), best)
        dp = np.maximum(stay, move) + S[t]
    out = [int(dp.argmax())]
    for t in range(B - 1, 0, -1):
        out.append(int(bp[t, out[-1]]))
    return out[::-1]
