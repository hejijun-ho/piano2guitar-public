"""Learned piano melody extractor (replaces the skyline in E for piano input).

A small Transformer encoder classifies every note of a 4-bar piano window as melody / not melody; training labels
are POP909's human MELODY track (train split only). Decoding keeps at most one note per onset (the most probable
above threshold). Input features are generic (no track names), so it applies to any piano MIDI:
pitch, bar index, position in bar, duration bin, #notes at the onset, rank from the top at the onset,
#sustained notes above it (sustain-aware skyline cue), and whether the skyline would pick it.
Feature set 2 (cfg feat=2) adds local context: distance below the highest / above the lowest pitch within +-1 beat,
interval to the top note of the previous / next onset, and whether the octave above is doubled at the onset.
Decoding: greedy (most probable note above threshold per onset) or, with lam > 0, a Viterbi path over onsets that
trades note logits against melodic leaps (penalty lam * |interval| / 12 between consecutive chosen notes)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .content import skyline
from .score import PNote
from .tokenizer import DUR_BINS, GRID

MAX_NOTES = 384
FIELDS1 = ("pitch", "bar", "pos", "dur", "cnt", "rank", "above", "sky")
FIELDS2 = FIELDS1 + ("below_max", "above_min", "prev_top", "next_top", "oct_dbl")
FIELDS = FIELDS1
SIZES = {"pitch": 128, "bar": 8, "pos": 96, "dur": len(DUR_BINS), "cnt": 9, "rank": 9, "above": 9, "sky": 2,
         "below_max": 26, "above_min": 50, "prev_top": 27, "next_top": 27, "oct_dbl": 2}


def featurize(notes: list[PNote], bars, feat: int = 1, max_notes: int = MAX_NOTES) -> tuple[list[PNote], dict]:
    ns = sorted(notes, key=lambda n: (n.onset, -n.pitch))[:max_notes]
    sky = {(m.onset, m.pitch) for m in skyline(ns)}
    starts = np.array([b.start for b in bars])
    by_on: dict[float, list] = {}
    for n in ns:
        by_on.setdefault(n.onset, []).append(n.pitch)
    fields = FIELDS2 if feat == 2 else FIELDS1
    f = {k: [] for k in fields}
    ons = sorted(by_on)
    top = {o: max(by_on[o]) for o in ons}
    oi = {o: i for i, o in enumerate(ons)}
    for n in ns:
        if feat == 2:
            near = [m.pitch for m in ns if abs(m.onset - n.onset) <= 1.0 + 1e-6]
            i = oi[n.onset]
            f["below_max"].append(int(np.clip(max(near) - n.pitch, 0, 25)))
            f["above_min"].append(int(np.clip(n.pitch - min(near), 0, 49)))
            f["prev_top"].append(int(np.clip(n.pitch - top[ons[i - 1]], -12, 12)) + 13 if i > 0 else 0)
            f["next_top"].append(int(np.clip(n.pitch - top[ons[i + 1]], -12, 12)) + 13 if i + 1 < len(ons) else 0)
            f["oct_dbl"].append(int(n.pitch + 12 in by_on[n.onset]))
        bi = int(np.clip(np.searchsorted(starts, n.onset + 1e-6, side="right") - 1, 0, len(bars) - 1))
        same = sorted(by_on[n.onset], reverse=True)
        above = sum(1 for m in ns if m.onset < n.onset < m.onset + m.dur - 1e-6 and m.pitch > n.pitch)
        f["pitch"].append(int(np.clip(n.pitch, 0, 127)))
        f["bar"].append(bi % 8)  # bar inside the window (mod 8 for long-context windows)
        f["pos"].append(int(np.clip(round((n.onset - bars[bi].start) * GRID), 0, 95)))
        f["dur"].append(int(np.abs(DUR_BINS - n.dur * GRID).argmin()))
        f["cnt"].append(min(len(same), 8))
        f["rank"].append(min(same.index(n.pitch), 8))
        f["above"].append(min(above, 8))
        f["sky"].append(int((n.onset, n.pitch) in sky))
    return ns, f


class MelodyNet(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, feat=1, dropout=0.1, max_notes=MAX_NOTES):
        super().__init__()
        self.fields = FIELDS2 if feat == 2 else FIELDS1
        self.emb = nn.ModuleDict({k: nn.Embedding(SIZES[k], d) for k in self.fields})
        self.order = nn.Embedding(max_notes, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                                                    norm_first=True), layers)
        self.out = nn.Linear(d, 1)

    def forward(self, x: dict, pad: torch.Tensor) -> torch.Tensor:
        L = pad.shape[1]
        h = sum(self.emb[k](x[k]) for k in self.fields) + self.order(torch.arange(L, device=pad.device))[None]
        return self.out(self.enc(h, src_key_padding_mask=pad)).squeeze(-1)


def batch(feats: list[dict], device="cpu"):
    L = max(max(len(f["pitch"]) for f in feats), 1)
    keys = list(feats[0].keys())
    x = {k: torch.zeros(len(feats), L, dtype=torch.long) for k in keys}
    pad = torch.ones(len(feats), L, dtype=torch.bool)
    for i, f in enumerate(feats):
        n = len(f["pitch"])
        for k in keys:
            x[k][i, :n] = torch.tensor(f[k], dtype=torch.long)
        pad[i, :n] = False
    return {k: v.to(device) for k, v in x.items()}, pad.to(device)


def decode(ns: list[PNote], prob: np.ndarray, thr: float = 0.5, lam: float = 0.0) -> list[PNote]:
    if lam > 0:
        return decode_viterbi(ns, prob, thr, lam)
    best: dict[float, tuple] = {}
    for n, p in zip(ns, prob):
        if p >= thr and (n.onset not in best or p > best[n.onset][0]):
            best[n.onset] = (p, n)
    return [best[o][1] for o in sorted(best)]


def decode_viterbi(ns: list[PNote], prob: np.ndarray, thr: float, lam: float) -> list[PNote]:
    """Per onset choose one note or none. Score: sum of (logit p - logit thr) of chosen notes minus
    lam * |interval| / 12 between consecutive chosen notes ("none" keeps the last chosen pitch)."""
    eps = 1e-6
    lt = np.log(thr / (1 - thr))
    by_on: dict[float, list] = {}
    for n, p in zip(ns, prob):
        by_on.setdefault(n.onset, []).append((n, float(np.log((p + eps) / (1 - p + eps)) - lt)))
    # state = last chosen pitch (None before the first); keep the best score per state
    states: dict = {None: (0.0, [])}
    for o in sorted(by_on):
        new: dict = {}
        for last, (sc, path) in states.items():
            if last not in new or sc > new[last][0]:  # choose none at this onset
                new[last] = (sc, path)
            for n, e in by_on[o]:
                s2 = sc + e - (lam * abs(n.pitch - last) / 12 if last is not None else 0.0)
                if n.pitch not in new or s2 > new[n.pitch][0]:
                    new[n.pitch] = (s2, path + [n])
        states = new
    return max(states.values(), key=lambda v: v[0])[1]


class MelodyExtractor:
    def __init__(self, path: str, device: str | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = MelodyNet(**ck.get("cfg", {}))
        self.net.load_state_dict(ck["model"])
        self.thr = ck.get("thr", 0.5)
        self.lam = ck.get("lam", 0.0)
        self.feat = ck.get("cfg", {}).get("feat", 1)
        self.max_notes = ck.get("cfg", {}).get("max_notes", MAX_NOTES)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, windows: list[tuple[list[PNote], list]], bs: int = 64) -> list[list[PNote]]:
        """windows: list of (notes, bars) -> melody per window."""
        out = []
        for i in range(0, len(windows), bs):
            chunk = [featurize(n, b, self.feat, self.max_notes) for n, b in windows[i:i + bs]]
            x, pad = batch([f for _, f in chunk], self.device)
            p = torch.sigmoid(self.net(x, pad)).float().cpu().numpy()
            out += [decode(ns, p[j, :len(ns)], self.thr, self.lam) for j, (ns, _) in enumerate(chunk)]
        return out
