"""Learned per-beat chord recogniser for piano input (replaces E's template/Viterbi chords for piano).

Trained on POP909 expert chord labels (train split only; selection on dev). Input: whole-song beat sequences
(cropped to windows of up to CTX beats for training), per beat
  chroma     duration-weighted pitch-class mass (normalised per beat)
  bass       pitch class of the lowest sounding note (one-hot)
  onset      pitch classes of notes starting in the beat (normalised)
  top        pitch class of the highest sounding note (one-hot; usually melody, which carries non-chord tones)
  silent     no sounding note
plus the beat's position in its bar. A bidirectional Transformer over beats predicts one of E's chord classes
(N + 12 roots x 11 qualities, p2g/content.py) per beat; decoding is a Viterbi pass over the log-probabilities with
one change penalty (tuned on dev). Labels are pitch-class rotations, so training uses all 12 transpositions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .content import N_CHORDS, QUAL_NAMES, beat_grid

NQ = len(QUAL_NAMES)
FEAT_DIM = 12 * 4 + 1
CTX = 128


def beat_features(notes, beats) -> np.ndarray:
    """(n_beats, FEAT_DIM) float32."""
    B = len(beats)
    F = np.zeros((B, FEAT_DIM), np.float32)
    if not notes or not B:
        F[:, 48] = 1
        return F
    starts = np.array([b[0] for b in beats])
    ends = starts + np.array([b[1] for b in beats])
    on = np.array([n.onset for n in notes])
    off = on + np.array([n.dur for n in notes])
    pit = np.array([n.pitch for n in notes])
    pcs = pit % 12
    ov = np.clip(np.minimum(off[None], ends[:, None]) - np.maximum(on[None], starts[:, None]), 0, None)
    ov = np.where(ov > 0, np.maximum(ov, 1 / 12), 0)
    snd = ov > 0
    for k in range(12):
        F[:, k] = ov[:, pcs == k].sum(1)
    tot = F[:, :12].sum(1, keepdims=True)
    F[:, :12] /= np.maximum(tot, 1e-9)
    has = snd.any(1)
    lo = np.where(snd, pit[None], 999).min(1)
    hi = np.where(snd, pit[None], -1).max(1)
    F[np.arange(B)[has], 12 + lo[has] % 12] = 1
    F[np.arange(B)[has], 36 + hi[has] % 12] = 1
    st = (on[None] >= starts[:, None] - 1e-6) & (on[None] < ends[:, None] - 1e-6)
    for k in range(12):
        F[:, 24 + k] = st[:, pcs == k].sum(1)
    F[:, 24:36] /= np.maximum(F[:, 24:36].sum(1, keepdims=True), 1e-9)
    F[:, 48] = (~has).astype(np.float32)
    return F


def beat_positions(bars) -> np.ndarray:
    pos = []
    for b in bars:
        n = len(beat_grid([b]))
        pos += list(range(min(n, 8)))[:n] + [7] * max(0, n - 8)
    return np.array(pos, np.int64)


def rotate(F: np.ndarray, y: np.ndarray, k: int):
    """Transpose features and labels by k semitones."""
    F2 = F.copy()
    for o in (0, 12, 24, 36):
        F2[:, o:o + 12] = np.roll(F[:, o:o + 12], k, axis=1)
    y2 = y.copy()
    m = y > 0
    r, q = (y[m] - 1) // NQ, (y[m] - 1) % NQ
    y2[m] = 1 + ((r + k) % 12) * NQ + q
    return F2, y2


class ChordNet(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, dropout=0.1, ctx=CTX):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, dropout=dropout, ctx=ctx)
        self.inp = nn.Linear(FEAT_DIM, d)
        self.bpos = nn.Embedding(8, d)
        self.apos = nn.Embedding(ctx, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, N_CHORDS)

    def forward(self, F, bpos, pad=None):
        T = F.shape[1]
        h = self.inp(F) + self.bpos(bpos) + self.apos(torch.arange(T, device=F.device))[None]
        return self.out(self.norm(self.enc(h, src_key_padding_mask=pad)))


def viterbi(logp: np.ndarray, tau: float) -> np.ndarray:
    T, C = logp.shape
    dp = logp[0].copy()
    bp = np.zeros((T, C), np.int32)
    for t in range(1, T):
        best = dp.argmax()
        move = dp[best] - tau
        bp[t] = np.where(dp >= move, np.arange(C), best)
        dp = np.maximum(dp, move) + logp[t]
    out = [int(dp.argmax())]
    for t in range(T - 1, 0, -1):
        out.append(int(bp[t, out[-1]]))
    return np.array(out[::-1])


@torch.no_grad()
def song_logprobs(model, F: np.ndarray, bpos: np.ndarray, device="cuda") -> np.ndarray:
    """Sliding windows of model.ctx beats (hop ctx/2), centre parts kept; returns (n_beats, N_CHORDS) log-probs."""
    ctx = model.cfg["ctx"]
    T = len(F)
    acc = np.zeros((T, N_CHORDS), np.float32)
    cnt = np.zeros(T, np.float32)
    starts = list(range(0, max(T - ctx, 0) + 1, ctx // 2))
    if starts[-1] + ctx < T:
        starts.append(T - ctx)
    for s in starts:
        e = min(s + ctx, T)
        x = torch.from_numpy(F[s:e])[None].to(device)
        b = torch.from_numpy(bpos[s:e])[None].to(device)
        lp = torch.log_softmax(model(x, b)[0].float(), -1).cpu().numpy()
        w = np.ones(e - s, np.float32)
        q = (e - s) // 4  # down-weight window edges (less context)
        if s > 0:
            w[:q] = 0.25
        if e < T:
            w[-q:] = 0.25
        acc[s:e] += lp * w[:, None]
        cnt[s:e] += w
    return acc / cnt[:, None]


class ChordExtractor:
    def __init__(self, path, device="cuda"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = ChordNet(**ck["cfg"]).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.tau = ck.get("tau", 0.0)
        self.device = device

    def __call__(self, notes, bars) -> list[int]:
        beats = beat_grid(bars)
        if not beats:
            return []
        F, bp = beat_features(notes, beats), beat_positions(bars)
        lp = song_logprobs(self.model, F, bp[:len(F)], self.device)
        return [int(c) for c in viterbi(lp, self.tau)]
