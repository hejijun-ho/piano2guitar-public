"""Batched sampling with KV cache + constrained decoding (§3.4)."""
from __future__ import annotations

import numpy as np
import torch

from .guitar import MAX_FRET, STANDARD_TUNING, fret_mm
from .tokenizer import GRID, MAX_CAPO, Tokenizer


class TabConstraint:
    """Grammar of tab tokens (+ optional physical masks). One instance per sequence."""

    def __init__(self, tok: Tokenizer, bars, physical: bool = False, max_fret: int = MAX_FRET,
                 s_max: float = 1e9, barre: bool = True, fingers: int = 4, max_capo: int = MAX_CAPO,
                 fixed_capo: int | None = None, lock: list[dict] | None = None):
        """lock (melody lock, optional): per bar {grid pos: pitch class}. At each such onset a note of that
        sounding pitch class must be played (no transposition); relaxed only where no legal note can satisfy it."""
        self.t = tok
        self.barlen = [round(b.length * GRID) for b in bars]
        self.nb = len(bars)
        self.physical, self.max_fret, self.s_max, self.barre, self.fingers = physical, max_fret, s_max, barre, fingers
        self.max_capo = max_capo
        self.phase, self.bi, self.pos, self.last_s, self.capo = "capo", -1, -1, 99, 0
        self.group: list[int] = []  # absolute frets of fretted notes at current onset
        self.done = False
        n = len(tok)
        self.pos_ids = np.where(tok.is_pos)[0]
        self.sf_ids = np.where(tok.is_sf)[0]
        self.dur_mask = tok.is_dur.copy()
        self.capo_mask = tok.is_capo & (tok.val <= max_capo)
        if fixed_capo is not None:
            self.capo_mask = tok.is_capo & (tok.val == fixed_capo)
        elif physical:  # a capo above the fret limit would leave no playable note
            self.capo_mask &= tok.val <= max_fret
        self.n = n
        self.lock = lock
        self.need_pc: int | None = None
        self.relaxed = 0
        open_p = np.array([STANDARD_TUNING[x] if 1 <= x <= 6 else 0 for x in tok.sf_string[self.sf_ids]])
        self.sf_pc0 = (open_p + tok.sf_fret[self.sf_ids]) % 12

    def _next_req(self) -> int | None:
        if not self.lock or self.bi < 0 or self.bi >= len(self.lock):
            return None
        later = [p for p in self.lock[self.bi] if p > self.pos]
        return min(later) if later else None

    def _lock_sf(self, m_sf: np.ndarray) -> np.ndarray:
        """Restrict sf tokens while the current melody onset is unsatisfied (keep notes on lower strings only if
        a matching note can still follow on a higher string); relax if nothing can match."""
        if self.need_pc is None:
            return m_sf
        cand = m_sf[self.sf_ids]
        match = cand & ((self.sf_pc0 + self.capo) % 12 == self.need_pc)
        if not match.any():
            self.need_pc, self.relaxed = None, self.relaxed + 1
            return m_sf
        smin = self.t.sf_string[self.sf_ids][match].min()
        keep = match | (cand & (self.t.sf_string[self.sf_ids] > smin))
        out = np.zeros_like(m_sf)
        out[self.sf_ids[keep]] = True
        return out

    def allowed(self) -> np.ndarray:
        t = self.t
        m = np.zeros(self.n, bool)
        if self.done:
            m[t.pad] = True
            return m
        if self.phase == "capo":
            return self.capo_mask.copy()
        if self.phase == "need_bar":
            m[t.bar] = True
            return m
        if self.phase == "need_sf":
            return self._lock_sf(self._sf_mask())
        if self.phase == "need_dur":
            return self.dur_mask.copy()
        # phase "free": after <bar> or after a complete note
        L = self.barlen[self.bi]
        pv = t.val[self.pos_ids]
        sf = self._lock_sf(self._sf_mask()) if self.pos >= 0 else np.zeros(self.n, bool)
        if self.need_pc is not None:  # melody onset still unsatisfied: only notes at this onset
            return sf
        nxt = self._next_req()
        ok = (pv > self.pos) & (pv < L)
        if nxt is not None:
            ok &= pv <= nxt  # cannot skip a melody onset
        m[self.pos_ids[ok]] = True
        m |= sf
        if nxt is None:
            if self.bi + 1 < self.nb:
                m[t.bar] = True
            else:
                m[t.eos] = True
        return m

    def _sf_mask(self) -> np.ndarray:
        t = self.t
        m = np.zeros(self.n, bool)
        s = t.sf_string[self.sf_ids]
        f = t.sf_fret[self.sf_ids]
        ok = s < self.last_s
        if self.physical:
            absf = f + self.capo
            ok &= absf <= self.max_fret
            fretted = f > 0
            if self.group:
                lo, hi = min(self.group), max(self.group)
                nlo, nhi = np.minimum(lo, absf), np.maximum(hi, absf)
                span = fret_mm(np.minimum(nhi, MAX_FRET + 12)) - fret_mm(nlo)
                ok &= ~fretted | (span <= self.s_max)
                cnt = {}
                for g in self.group:
                    cnt[g] = cnt.get(g, 0) + 1
                for i in np.where(ok & fretted)[0]:
                    c2 = dict(cnt)
                    c2[absf[i]] = c2.get(absf[i], 0) + 1
                    if self._fingers(c2) > self.fingers:
                        ok[i] = False
        m[self.sf_ids[ok]] = True
        return m

    def _fingers(self, cnt: dict) -> int:
        lo = min(cnt)
        need = 0
        for fr, k in cnt.items():
            need += 1 if (fr == lo and k >= 2 and self.barre) else k
        return need

    def update(self, tid: int):
        t = self.t
        if self.done:
            return
        if self.phase == "capo":
            self.capo = int(t.val[tid])
            self.phase = "need_bar"
        elif tid == t.bar:
            self.bi += 1
            self.pos, self.last_s, self.group = -1, 99, []
            self.need_pc = None
            self.phase = "free"
        elif tid == t.eos:
            self.done = True
        elif t.is_pos[tid]:
            self.pos, self.last_s, self.group = int(t.val[tid]), 99, []
            self.need_pc = None
            if self.lock and 0 <= self.bi < len(self.lock):
                self.need_pc = self.lock[self.bi].get(self.pos)
            self.phase = "need_sf"
        elif t.is_sf[tid]:
            self.last_s = int(t.sf_string[tid])
            f = int(t.sf_fret[tid])
            if self.need_pc is not None and (STANDARD_TUNING[self.last_s] + self.capo + f) % 12 == self.need_pc:
                self.need_pc = None
            if f > 0:
                self.group.append(f + self.capo)
            self.phase = "need_dur"
        elif t.is_dur[tid]:
            self.phase = "free"


@torch.no_grad()
def generate(model, tok: Tokenizer, prompts: list[list[int]], constraints: list | None = None,
             temperature: float = 1.0, top_p: float = 1.0, max_new: int = 600, greedy: bool = False,
             return_masks: bool = False):
    """Returns list of generated id lists (without prompt; ends with <eos> if finished).
    return_masks: also return, per sequence, the (len, vocab) bool array of tokens the constraint allowed at each step."""
    dev = next(model.parameters()).device
    max_len = model.cfg.max_len
    B = len(prompts)
    P = max(len(p) for p in prompts)
    ids = torch.full((B, P), tok.pad, dtype=torch.long)
    valid = torch.zeros((B, P), dtype=torch.bool)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):] = torch.tensor(p)
        valid[i, P - len(p):] = True
    ids, valid = ids.to(dev), valid.to(dev)
    positions = (valid.long().cumsum(1) - 1).clamp(min=0)
    caches = [{} for _ in model.blocks]
    causal = torch.tril(torch.ones(P, P, dtype=torch.bool, device=dev))
    mask = (causal[None] & valid[:, None, :])[:, None]  # (B,1,P,P)
    mask = mask | torch.eye(P, dtype=torch.bool, device=dev)[None, None]  # keep pad rows finite
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = model(ids, caches=caches, attn_mask=mask, positions=positions)[:, -1].float()
    cur_pos = positions[:, -1] + 1
    key_valid = valid
    out = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    masks = [[] for _ in range(B)]
    for step in range(max_new):
        if constraints is not None:
            am = np.stack([c.allowed() for c in constraints])[:, :logits.shape[-1]]
            dead = ~am.any(1)
            if dead.any():  # dead end (no legal token): end that sequence instead of sampling from NaN
                am[dead, tok.eos] = True
            if return_masks:
                fin = finished.tolist()
                for i in range(B):
                    if not fin[i]:
                        masks[i].append(am[i].copy())
            am = torch.from_numpy(am).to(dev)
            logits = logits.masked_fill(~am, float("-inf"))
        if greedy:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / temperature, -1)
            if top_p < 1.0:
                sp, si = probs.sort(-1, descending=True)
                cs = sp.cumsum(-1)
                sp[(cs - sp) > top_p] = 0
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
            nxt = torch.multinomial(probs, 1)[:, 0]
        nxt = torch.where(finished, torch.full_like(nxt, tok.pad), nxt)
        nl = nxt.tolist()
        for i in range(B):
            if not finished[i]:
                out[i].append(nl[i])
                if constraints is not None:
                    constraints[i].update(nl[i])
        finished |= nxt == tok.eos
        finished |= cur_pos >= max_len  # out of positions: truncate (no <eos> -> gate fails)
        if bool(finished.all()):
            break
        key_valid = torch.cat([key_valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(nxt[:, None], caches=caches, attn_mask=key_valid[:, None, None, :],
                           positions=cur_pos.clamp(max=max_len - 1)[:, None])[:, -1].float()
        cur_pos = cur_pos + 1
    if return_masks:
        return out, [np.stack(m) if m else np.zeros((0, logits.shape[-1]), bool) for m in masks]
    return out


def melody_lock(bars, melody) -> list[dict]:
    """Per bar {grid pos: pitch class} of the content melody (onsets relative to the window start)."""
    from .tokenizer import MAX_POS
    lock = [{} for _ in bars]
    for m in melody:
        for bi, b in enumerate(bars):
            if b.start - 1e-6 <= m.onset < b.start + b.length - 1e-6:
                p = round((m.onset - b.start) * GRID)
                if p < MAX_POS:
                    lock[bi].setdefault(p, m.pitch % 12)
                break
    return lock


def constraint_for(tok, bars, cond: dict | None, mode: str, lock: list[dict] | None = None):
    """mode: none | grammar | full (grammar + user/physical limits from cond); lock: optional melody lock."""
    if mode == "none":
        return None
    from .rewards.fingering import default_profile
    hp = default_profile()
    cond = cond or {}
    fixed = int(cond["capo"]) if "capo" in cond else None
    if mode == "grammar":
        return TabConstraint(tok, bars, fixed_capo=fixed, lock=lock)
    s_max = float(cond["span"]) if cond.get("span", "any") != "any" else hp.s_max
    mf = int(cond["maxfret"]) if cond.get("maxfret", "any") != "any" else MAX_FRET
    return TabConstraint(tok, bars, physical=True, max_fret=mf, s_max=s_max, barre=cond.get("barre") != "no",
                         fixed_capo=fixed, lock=lock)
