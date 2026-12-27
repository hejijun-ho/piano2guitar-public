"""Single-vocabulary tokenizer for the decoder-only arranger (§3.2).

<bos> [cond] <content> {<bar> [ts] (pos [ch] [p d])*}* [<ctx> {tab bar}] <tab> capo {<bar> (pos (sf d)+)*}* <eos>
Tab notes inside one onset are ordered low string -> high string (6 -> 1), strictly, so the grammar itself
forbids two notes on one string at one onset (gate check iv).
"""
from __future__ import annotations

import numpy as np

from .content import N_CHORDS, Content
from .guitar import MAX_FRET, pitch_of
from .score import Bar, PNote, Tab, TabNote

GRID = 12
MAX_POS = 96
DUR_BINS = np.array([1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 36, 48, 60, 72, 96])  # in 1/12 quarter
MAX_CAPO = 7

COND_GROUPS = {
    "diff": ["any", "beg", "int", "adv"],
    "span": ["any", "60", "70", "80", "90", "100", "120"],
    "barre": ["any", "yes", "no"],
    "maxfret": ["any", "5", "7", "9", "12", "15", "19"],
}
SPAN_BUCKETS = [60, 70, 80, 90, 100, 120]
MAXFRET_BUCKETS = [5, 7, 9, 12, 15, 19]


class Tokenizer:
    def __init__(self):
        toks = ["<pad>", "<bos>", "<eos>", "<content>", "<tab>", "<ctx>", "<bar>", "<unk>", "<rep>"]
        for g, vals in COND_GROUPS.items():
            toks += [f"{g}_{v}" for v in vals]
        toks += [f"ts_{n}_{d}" for d in (2, 4, 8, 16) for n in range(1, 16)]
        toks += [f"pos_{i}" for i in range(MAX_POS)]
        toks += [f"d_{i}" for i in range(len(DUR_BINS))]
        toks += [f"ch_{i}" for i in range(N_CHORDS)]
        toks += [f"p_{i}" for i in range(21, 109)]
        toks += [f"capo_{i}" for i in range(MAX_CAPO + 1)]
        toks += [f"sf_{s}_{f}" for s in range(1, 7) for f in range(MAX_FRET + 1)]
        toks += [f"capoc_{i}" for i in range(MAX_CAPO + 1)]  # capo as an input condition (appended: ids stable)
        toks += ["<draft>"]  # rule-based draft arrangement in the prompt (draft-refinement Stage 1)
        toks += ["tex_full", "tex_thin"]  # texture condition: original tab vs simplified target (optional)
        self.itos = toks
        self.stoi = {t: i for i, t in enumerate(toks)}
        self.pad, self.bos, self.eos = self.stoi["<pad>"], self.stoi["<bos>"], self.stoi["<eos>"]
        self.tab, self.ctx, self.bar, self.content = (self.stoi[x] for x in ("<tab>", "<ctx>", "<bar>", "<content>"))
        n = len(toks)
        self.is_pos = np.zeros(n, bool)
        self.is_dur = np.zeros(n, bool)
        self.is_sf = np.zeros(n, bool)
        self.is_capo = np.zeros(n, bool)
        self.sf_string = np.zeros(n, np.int64)
        self.sf_fret = np.zeros(n, np.int64)
        self.val = np.zeros(n, np.int64)
        for i, t in enumerate(toks):
            if t.startswith("pos_"):
                self.is_pos[i], self.val[i] = True, int(t[4:])
            elif t.startswith("d_"):
                self.is_dur[i], self.val[i] = True, int(t[2:])
            elif t.startswith("sf_"):
                _, s, f = t.split("_")
                self.is_sf[i], self.sf_string[i], self.sf_fret[i] = True, int(s), int(f)
            elif t.startswith("capo_"):
                self.is_capo[i], self.val[i] = True, int(t[5:])

    def __len__(self):
        return len(self.itos)

    # ---------- encoding ----------
    @staticmethod
    def dur_bin(q: float) -> int:
        return int(np.abs(np.log(DUR_BINS) - np.log(max(q * GRID, 1))).argmin())

    def encode_cond(self, cond: dict) -> list[int]:
        ids = [self.stoi[f"{g}_{cond.get(g, 'any')}"] for g in COND_GROUPS]
        if "capo" in cond:
            ids.append(self.stoi[f"capoc_{cond['capo']}"])
        if "tex" in cond:
            ids.append(self.stoi[f"tex_{cond['tex']}"])
        return ids

    def encode_content(self, c: Content) -> list[int]:
        out = [self.content]
        last_ts = None
        beat_lab = {round(s * GRID): lab for (s, _), lab in zip(c.beats, c.chords)}
        mel = {}
        for m in c.melody:
            mel.setdefault(round(m.onset * GRID), m)
        for b in c.bars:
            out.append(self.bar)
            if (b.num, b.den) != last_ts:
                out.append(self.stoi.get(f"ts_{b.num}_{b.den}", self.stoi["<unk>"]))
                last_ts = (b.num, b.den)
            s0, s1 = round(b.start * GRID), round((b.start + b.length) * GRID)
            for t in sorted(k for k in set(beat_lab) | set(mel) if s0 <= k < s1):
                pos = t - s0
                if pos >= MAX_POS:
                    continue
                out.append(self.stoi[f"pos_{pos}"])
                if t in beat_lab:
                    out.append(self.stoi[f"ch_{beat_lab[t]}"])
                if t in mel:
                    m = mel[t]
                    out += [self.stoi[f"p_{min(max(m.pitch, 21), 108)}"], self.stoi[f"d_{self.dur_bin(m.dur)}"]]
        return out

    def encode_tab_bars(self, tab: Tab) -> list[int]:
        out = []
        for b in tab.bars:
            out.append(self.bar)
            groups: dict[int, list[TabNote]] = {}
            for n in tab.notes:
                if b.start - 1e-6 <= n.onset < b.start + b.length - 1e-6:
                    groups.setdefault(round((n.onset - b.start) * GRID), []).append(n)
            for pos in sorted(groups):
                if pos >= MAX_POS:
                    continue
                out.append(self.stoi[f"pos_{pos}"])
                seen = set()
                for n in sorted(groups[pos], key=lambda n: -n.string):
                    if n.string in seen or n.fret > MAX_FRET:
                        continue
                    seen.add(n.string)
                    out += [self.stoi[f"sf_{n.string}_{n.fret}"], self.stoi[f"d_{self.dur_bin(n.dur)}"]]
        return out

    def encode_prompt(self, content: Content, cond: dict, ctx_tab: Tab | None = None,
                      rep_tab: Tab | None = None, draft_tab: Tab | None = None) -> list[int]:
        """ctx_tab = previous bar of tab (T1b continuity); rep_tab = earlier arrangement of a repeated section (T1c);
        draft_tab = rule-based draft (B2) to be refined."""
        ids = [self.bos] + self.encode_cond(cond) + self.encode_content(content)
        if draft_tab is not None and draft_tab.notes:
            ids += [self.stoi["<draft>"], self.stoi[f"capo_{min(draft_tab.capo, MAX_CAPO)}"]] + \
                self.encode_tab_bars(draft_tab)
        if rep_tab is not None and rep_tab.notes:
            ids += [self.stoi["<rep>"], self.stoi[f"capo_{min(rep_tab.capo, MAX_CAPO)}"]] + self.encode_tab_bars(rep_tab)
        if ctx_tab is not None and ctx_tab.notes:
            ids += [self.ctx, self.stoi[f"capo_{min(ctx_tab.capo, MAX_CAPO)}"]] + self.encode_tab_bars(ctx_tab)
        return ids + [self.tab]

    def encode_target(self, tab: Tab) -> list[int]:
        return [self.stoi[f"capo_{min(tab.capo, MAX_CAPO)}"]] + self.encode_tab_bars(tab) + [self.eos]

    # ---------- decoding / gate grammar ----------
    def decode_tab(self, ids, bars: list[Bar], tuning, tempo: float, max_fret: int = MAX_FRET):
        """Parse generated tab tokens (after <tab>) -> (Tab | None, error | None). Implements gate (i)-(iii)."""
        ids = list(ids)
        if not ids or not self.is_capo[ids[0]]:
            return None, "no_capo"
        capo = int(self.val[ids[0]])
        notes, bi, pos, last_s, i = [], -1, -1, 99, 1
        while i < len(ids):
            t = ids[i]
            if t == self.eos:
                break
            if t == self.bar:
                bi += 1
                if bi >= len(bars):
                    return None, "too_many_bars"
                pos, last_s = -1, 99
                i += 1
            elif self.is_pos[t]:
                p = int(self.val[t])
                if bi < 0 or p <= pos or p >= round(bars[bi].length * GRID):
                    return None, "bad_pos"
                pos, last_s = p, 99
                i += 1
            elif self.is_sf[t]:
                if pos < 0 or i + 1 >= len(ids) or not self.is_dur[ids[i + 1]]:
                    return None, "bad_note"
                s, f = int(self.sf_string[t]), int(self.sf_fret[t])
                if s >= last_s:
                    return None, "string_order"
                if f + capo > max_fret:
                    return None, "fret_range"
                last_s = s
                dur = DUR_BINS[self.val[ids[i + 1]]] / GRID
                on = bars[bi].start + pos / GRID
                notes.append(TabNote(on, float(dur), s, f, pitch_of(s, f, tuning, capo)))
                i += 2
            else:
                return None, f"bad_token:{self.itos[t]}"
        else:
            return None, "no_eos"
        if bi != len(bars) - 1:
            return None, "bar_count"
        return Tab(notes, bars, tuning, capo, tempo), None


def tab_pitch_notes(tab: Tab) -> list[PNote]:
    return [PNote(n.onset, n.dur, n.pitch) for n in tab.notes]
