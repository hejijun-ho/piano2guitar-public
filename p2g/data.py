"""Windowing, hindsight conditions, augmentation (§3.5) and the Stage-1 dataset."""
from __future__ import annotations

import random

import numpy as np
import torch

from .content import QUAL_NAMES, Content, chord_index, chord_of, chord_tones, extract
from .guitar import MAX_FRET
from .score import PNote, Tab, TabNote, slice_bars
from .tokenizer import MAX_CAPO, MAXFRET_BUCKETS, SPAN_BUCKETS, Tokenizer, tab_pitch_notes

NB = 4  # bars per window


def window_tab(tab: Tab, i0: int, i1: int) -> Tab:
    base = tab.bars[i0].start
    end = tab.bars[i1 - 1].start + tab.bars[i1 - 1].length
    notes = [TabNote(n.onset - base, min(n.dur, end - n.onset), n.string, n.fret, n.pitch)
             for n in tab.notes if base - 1e-6 <= n.onset < end - 1e-6]
    return Tab(notes, slice_bars(tab.bars, i0, i1), tab.tuning, tab.capo, tab.tempo)


def window_notes(notes, bars, i0, i1):
    base = bars[i0].start
    end = bars[i1 - 1].start + bars[i1 - 1].length
    return [PNote(n.onset - base, min(n.dur, end - n.onset), n.pitch) for n in notes
            if base - 1e-6 <= n.onset < end - 1e-6]


def melody_key(c: Content):
    return {(round(m.onset * 12), m.pitch) for m in c.melody}


def find_repeat(keys: list[set], starts: list[int], ends: list[int], k: int, thr: float = 0.8):
    """Earliest non-overlapping earlier window whose melody matches window k (self-similarity)."""
    a = keys[k]
    if len(a) < 4:
        return None
    for j in range(k):
        if ends[j] > starts[k]:
            break
        b = keys[j]
        if b and len(a & b) / max(len(a), len(b)) >= thr:
            return j
    return None


# ---------------- hindsight conditions ----------------

def tab_physical_stats(tab: Tab, fr) -> dict:
    absf = [n.fret + tab.capo for n in tab.notes if n.fret > 0]
    return {"max_span": max(fr.spans) if fr.spans else 0.0, "barre": any(fr.barres),
            "max_fret": max(absf) if absf else 0}


def level_of(D: float, ph: dict) -> str:
    return "beg" if D < ph["d_q33"] else "int" if D < ph["d_q67"] else "adv"


def hindsight_cond(st: dict, rng: random.Random, p_drop: float = 0.25, p_loose: float = 0.3) -> dict:
    """Conditions measured from the target tab, used as upper bounds; randomly dropped/loosened."""
    c = {"diff": st["level"]}
    span = next((b for b in SPAN_BUCKETS if b >= st["max_span"]), None)
    if span is not None:
        i = SPAN_BUCKETS.index(span)
        if rng.random() < p_loose:
            i = rng.randint(i, len(SPAN_BUCKETS) - 1)
        c["span"] = str(SPAN_BUCKETS[i])
    c["barre"] = "yes" if st["barre"] else ("no" if rng.random() > p_loose else "yes")
    mf = next((b for b in MAXFRET_BUCKETS if b >= st["max_fret"]), None)
    if mf is not None:
        i = MAXFRET_BUCKETS.index(mf)
        if rng.random() < p_loose:
            i = rng.randint(i, len(MAXFRET_BUCKETS) - 1)
        c["maxfret"] = str(MAXFRET_BUCKETS[i])
    for k in list(c):
        if rng.random() < p_drop:
            c.pop(k)
    return c


# ---------------- augmentation ----------------

def shift_content(c: Content, k: int) -> Content:
    mel = [PNote(m.onset, m.dur, m.pitch + k) for m in c.melody]
    chords = []
    for idx in c.chords:
        r, q = chord_of(idx)
        chords.append(idx if r is None else chord_index((r + k) % 12, q))
    return Content(mel, c.beats, chords, c.bars, [b + k if b >= 0 else b for b in c.bass])


def virtual_capo(tab: Tab, c: Content, k: int):
    if k == 0:
        return tab, c
    notes = [TabNote(n.onset, n.dur, n.string, n.fret, n.pitch + k) for n in tab.notes]
    return Tab(notes, tab.bars, tab.tuning, tab.capo + k, tab.tempo), shift_content(c, k)


ENRICH = {"maj": ["maj7", "dom7"], "min": ["min7"], "dom7": ["dom7"], "sus4": ["dom7"]}


def pianoize(c: Content, rng: random.Random, p_oct=0.5, p_enrich=0.3, p_dense=0.3, p_noise=0.08) -> Content:
    """Make guitar-derived content look piano-derived: melody up an octave, richer chord labels,
    denser melody rhythm, and chord-label noise matching the extractor's error rate on piano (E1)."""
    mel = list(c.melody)
    if rng.random() < p_oct:
        mel = [PNote(m.onset, m.dur, m.pitch + 12) for m in mel]
    if rng.random() < p_dense:
        new = []
        for m in mel:
            if m.dur >= 1.0 and rng.random() < 0.5:
                h = round(m.dur * 6) / 12
                new += [PNote(m.onset, h, m.pitch), PNote(m.onset + h, m.dur - h, m.pitch)]
            else:
                new.append(m)
        mel = new
    chords = list(c.chords)
    i = 0
    while i < len(chords):
        j = i
        while j + 1 < len(chords) and chords[j + 1] == chords[i]:
            j += 1
        r, q = chord_of(chords[i])
        if r is not None:
            new = chords[i]
            if q in ENRICH and rng.random() < p_enrich:
                new = chord_index(r, rng.choice(ENRICH[q]))
            if rng.random() < p_noise:
                new = chord_index((r + rng.choice([5, 7, 9])) % 12, rng.choice(QUAL_NAMES[:2]))
            chords[i:j + 1] = [new] * (j - i + 1)
        i = j + 1
    return Content(mel, c.beats, chords, c.bars, c.bass)


def thin_melody(c: Content, rng: random.Random, keep_strong=0.95, keep_weak=0.6) -> Content:
    """Drop skyline notes the way a real melody differs from the skyline: notes on a beat or >= 1 beat long are
    kept with p keep_strong, short off-beat notes with p keep_weak (first note always kept)."""
    mel = []
    for i, m in enumerate(c.melody):
        bi = max(j for j, b in enumerate(c.bars) if b.start <= m.onset + 1e-6) if c.bars else 0
        on_beat = abs((m.onset - c.bars[bi].start) * 1.0 - round(m.onset - c.bars[bi].start)) < 1e-6 if c.bars else True
        if i == 0 or rng.random() < (keep_strong if on_beat or m.dur >= 1.0 - 1e-6 else keep_weak):
            mel.append(m)
    return Content(mel, c.beats, c.chords, c.bars, c.bass)


def messy(c: Content, rng: random.Random, p_shift=0.3, p_drop=0.1, p_chord=0.3) -> Content:
    """Content as it comes out of an imperfect timing front end (beat tracker / quantiser on unsteady playing):
    melody onsets off by one 16th (p_shift), melody notes lost (p_drop), chord changes one beat early or late
    (p_chord). Rates are illustrative, NOT tuned or measured."""
    end = c.bars[-1].start + c.bars[-1].length if c.bars else None
    mel = []
    for i, m in enumerate(c.melody):
        if i > 0 and rng.random() < p_drop:
            continue
        on = m.onset
        if rng.random() < p_shift:
            on = max(0.0, on + rng.choice([-0.25, 0.25]))
            if end is not None:
                on = min(on, end - 0.25)
        mel.append(PNote(on, max(m.dur - (on - m.onset), 0.25), m.pitch))
    mel = sorted({round(m.onset, 4): m for m in sorted(mel, key=lambda m: m.pitch)}.values(), key=lambda m: m.onset)
    ch = list(c.chords)
    for i in range(1, len(ch)):
        if ch[i] != ch[i - 1] and rng.random() < p_chord:
            if rng.random() < 0.5:
                ch[i] = ch[i - 1]          # change one beat late
            else:
                ch[i - 1] = ch[i]          # change one beat early
    return Content(mel, c.beats, ch, c.bars, c.bass)


def pseudo_piano(tab: Tab, c: Content, rng: random.Random) -> Content:
    """Render a guitar tab as a piano-like score and run the real extractor E on it (alternative self-supervised
    source): right hand = tab melody (often an octave up), left hand = bass + chord accompaniment in a random pattern
    (block / broken / Alberti / sustained), plus the tab's own inner voices. The content then carries E's actual
    error profile on piano textures instead of label-level noise."""
    notes = tab_pitch_notes(tab)
    mel = {(round(m.onset * 12), m.pitch) for m in c.melody}
    up = rng.choice([0, 12, 12, 12, 24]) if c.melody and max(m.pitch for m in c.melody) < 84 else 0
    out = [PNote(n.onset, n.dur, n.pitch + up) for n in notes if (round(n.onset * 12), n.pitch) in mel]
    inner = [n for n in notes if (round(n.onset * 12), n.pitch) not in mel]
    if rng.random() < 0.6:
        out += [PNote(n.onset, n.dur, n.pitch + (12 if up and rng.random() < 0.5 else 0)) for n in inner]
    pattern = rng.choice(["block", "broken", "alberti", "sustain"])
    p_bass, p_fill = rng.uniform(0.6, 1.0), rng.uniform(0.5, 1.0)
    for a, b, ch in c.segments():
        tones = chord_tones(ch)
        if not tones:
            continue
        root = chord_of(ch)[0]
        pcs = sorted(tones, key=lambda pc: (pc - root) % 12)
        if rng.random() < p_bass:
            out.append(PNote(a, b - a, 36 + root if root >= 4 else 48 + root))
        if rng.random() > p_fill:
            continue
        chord = sorted(48 + pc if pc >= 7 else 60 + pc for pc in pcs[:4])
        if pattern in ("block", "sustain"):
            step = (b - a) if pattern == "sustain" else 1.0
            t = a
            while t < b - 1e-6:
                out += [PNote(t, min(step, b - t), q) for q in chord]
                t += step
        else:
            seq = chord if pattern == "broken" else [chord[0], chord[-1], chord[len(chord) // 2], chord[-1]]
            t, i = a, 0
            while t < b - 1e-6:
                out.append(PNote(t, min(0.5, b - t), seq[i % len(seq)]))
                t += 0.5
                i += 1
    return extract(out, tab.bars)


def simplify(tab: Tab, c: Content, rng: random.Random) -> Tab:
    """Thinned version of a real tab: keep the melody (skyline), keep the bass at chord changes with some
    probability, drop a random share of the remaining notes; optionally drop notes above a random max fret."""
    mel = {(round(m.onset * 12), m.pitch) for m in c.melody}
    seg_starts = {round(a * 12) for a, _, _ in c.segments()}
    lows: dict[int, int] = {}
    for n in tab.notes:
        k = round(n.onset * 12)
        lows[k] = min(lows.get(k, 999), n.pitch)
    q = rng.uniform(0.3, 1.0)
    keep_bass = rng.random() < 0.7
    cap = rng.choice([None, None, 5, 7, 9])
    out = []
    for n in tab.notes:
        k = round(n.onset * 12)
        if (k, n.pitch) in mel:
            out.append(n)
        elif keep_bass and k in seg_starts and n.pitch == lows[k]:
            out.append(n)
        elif rng.random() > q and (cap is None or n.fret + tab.capo <= cap):
            out.append(n)
    t = Tab(out, tab.bars, tab.tuning, tab.capo, tab.tempo)
    if rng.random() < 0.6:
        from .baselines import refinger
        if rng.random() < 0.4 and out and min(n.pitch for n in out) - 12 >= min(tab.tuning[1:]) + tab.capo:
            t = Tab([TabNote(n.onset, n.dur, n.string, n.fret, n.pitch - 12) for n in out], tab.bars, tab.tuning,
                    tab.capo, tab.tempo)  # global octave shift (allowed op); re-fingered below
        t = refinger(t, low_bias=rng.choice([0.02, 0.05, 0.1]))
    return t


def measured_stats(tab: Tab) -> dict:
    from .rewards import fingering as F
    from .rewards.total import physics
    fr = F.viterbi(tab)
    st = tab_physical_stats(tab, fr)
    st["level"] = level_of(F.difficulty(fr), physics())
    return st


class Stage1Dataset(torch.utils.data.Dataset):
    """GAPS windows -> (prompt, target). Self-supervised: target is the original tab (§3.1 step 2)."""

    def __init__(self, samples, tok: Tokenizer, train: bool, aug: dict | None = None, max_len: int = 1024,
                 seed: int = 0):
        self.s, self.tok, self.train, self.max_len = samples, tok, train, max_len
        self.aug = aug or {}
        self.rng = random.Random(seed)
        self.by_key = {(x["id"], x["i0"]): x for x in samples}

    def __len__(self):
        return len(self.s)

    def build(self, x, rng):
        tab, c = x["tab"], x["content"]
        prev = x.get("prev")
        rep = self.by_key.get((x["id"], x["rep_i0"])) if x.get("rep_i0") is not None else None
        rep_tab = rep["tab"] if rep is not None else None
        if self.train:
            if self.aug.get("capo", 0) > 0 and rng.random() < self.aug.get("p_capo", 0.5):
                absmax = max([n.fret + tab.capo for n in tab.notes] + [0])
                kmax = min(self.aug["capo"], MAX_CAPO - tab.capo, MAX_FRET - absmax)
                k = rng.randint(1, kmax) if kmax >= 1 else 0
                tab, c = virtual_capo(tab, c, k)
                if prev is not None:
                    prev, _ = virtual_capo(prev, c, k)
                if rep_tab is not None:
                    rep_tab, _ = virtual_capo(rep_tab, c, k)
            c_base = c  # content after the capo shift, before content augmentations (InfoNCE view B starts here)
            stats = x["stats"]
            simplified = False
            if self.aug.get("p_simplify", 0) > 0 and rng.random() < self.aug["p_simplify"]:
                tab = simplify(tab, c, rng)  # content stays E(original); conditions measured on the thinned tab
                stats = measured_stats(tab)
                simplified = True
            if self.aug.get("p_tmel", 0) > 0 and rng.random() < self.aug["p_tmel"]:
                # true-melody-like content: a sparser melody than the tab's skyline, target = full tab, so the model
                # learns to keep playing accompaniment between melody notes (human / learned melodies on POP909 have
                # ~.78x the skyline's notes; thin_melody keeps ~.78)
                c = thin_melody(c, rng)
            if self.aug.get("p_pseudo", 0) > 0 and rng.random() < self.aug["p_pseudo"]:
                c = pseudo_piano(x["tab"], x["content"], rng)  # E(pseudo-piano rendering of the original tab)
            elif self.aug.get("pianoize", 0) > 0 and rng.random() < self.aug["pianoize"]:
                c = pianoize(c, rng, **{k: self.aug[k] for k in ("p_oct", "p_enrich", "p_dense", "p_noise")
                                        if k in self.aug})
            if self.aug.get("p_messy", 0) > 0 and rng.random() < self.aug["p_messy"]:
                c = messy(c, rng)
            cond = hindsight_cond(stats, rng, self.aug.get("p_drop", 0.25), self.aug.get("p_loose", 0.3))
            if self.aug.get("capo_cond") and rng.random() > self.aug.get("p_drop", 0.25):
                cond["capo"] = str(tab.capo)
            if self.aug.get("tex_cond") and rng.random() > self.aug.get("p_drop_tex", 0.1):
                cond["tex"] = "thin" if simplified else "full"  # separates real textures from thinned targets
            if rng.random() > self.aug.get("p_ctx", 0.5):
                prev = None
            if rng.random() > self.aug.get("p_rep", 0.7):
                rep_tab = None
        else:
            cond = {"tex": "full"} if self.aug.get("tex_cond") else {}
            prev = rep_tab = None
        draft = None
        if self.aug.get("p_draft", 0) > 0 and x.get("draft") is not None and \
                (not self.train or rng.random() < self.aug["p_draft"]):
            draft = x["draft"]
        prompt = self.tok.encode_prompt(c, cond, prev, rep_tab, draft)
        target = self.tok.encode_target(tab)
        short = False
        if len(prompt) + len(target) > self.max_len:
            prompt = self.tok.encode_prompt(c, cond, draft_tab=draft)
            short = True
            if len(prompt) + len(target) > self.max_len:
                return None
        if not (self.train and self.aug.get("nce")):
            return prompt, target
        # InfoNCE view B: the same window's content, independently made piano-like (always pianoized, melody thinned
        # with p_tmel); same conditions and context, so the two prompts differ only in how the content looks
        cb = thin_melody(c_base, rng) if rng.random() < self.aug.get("p_tmel", 0) else c_base
        cb = pianoize(cb, rng, **{k: self.aug[k] for k in ("p_oct", "p_enrich", "p_dense", "p_noise") if k in self.aug})
        if self.aug.get("nce_messy"):  # timing-front-end errors on top: the view a beginner's playing would give
            cb = messy(cb, rng)
        if self.aug.get("nce_bare"):  # content only: no conditions/context, so matching must use the content itself
            pb = self.tok.encode_prompt(cb, {})
        else:
            pb = self.tok.encode_prompt(cb, cond, draft_tab=draft) if short else \
                self.tok.encode_prompt(cb, cond, prev, rep_tab, draft)
        return prompt, target, pb[: self.max_len]

    def __getitem__(self, i):
        x = self.s[i]
        out = self.build(x, self.rng)
        tries = 0
        while out is None and tries < 5:
            x = self.s[self.rng.randrange(len(self.s))]
            out = self.build(x, self.rng)
            tries += 1
        prompt, target = out[0], out[1]
        ids = prompt + target
        labels = [-100] * len(prompt) + target
        if len(out) == 2:
            return torch.tensor(ids[:-1]), torch.tensor(labels[1:])
        # + InfoNCE: view-B prompt, index of the last prompt token of view A (<tab>), piece id (no in-piece negatives)
        return (torch.tensor(ids[:-1]), torch.tensor(labels[1:]), torch.tensor(out[2]), len(prompt) - 1,
                hash(str(x["id"])) % (2 ** 31))


def collate_nce(batch, pad_id: int):
    ids, lab = collate([(b[0], b[1]) for b in batch], pad_id)
    Lb = max(len(b[2]) for b in batch)
    pb = torch.full((len(batch), Lb), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        pb[i, : len(b[2])] = b[2]
    ia = torch.tensor([b[3] for b in batch])
    ib = torch.tensor([len(b[2]) - 1 for b in batch])
    piece = torch.tensor([b[4] for b in batch])
    return ids, lab, pb, ia, ib, piece


def collate(batch, pad_id: int):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = x
        lab[i, : len(y)] = y
    return ids, lab


def content_of_tab(tab: Tab) -> Content:
    return extract(tab_pitch_notes(tab), tab.bars)


def np_stats(x):
    return {k: float(v) for k, v in zip(["p5", "p50", "p95"], np.percentile(x, [5, 50, 95]))}
