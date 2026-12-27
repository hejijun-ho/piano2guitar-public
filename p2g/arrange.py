"""Full-song arrangement: cut a piano MIDI into 4-bar segments, generate each segment with the model, stitch.

The model only ever sees 4 bars. Joining segments raises problems the per-segment metrics cannot see (capo changes,
hand jumps and octave jumps at the seams). Options to handle them:
  fix_capo  the capo chosen for the first segment is forced (decoder mask) on all later segments;
  ctx       the last bar of the previous segment's tab is put in the prompt (<ctx>, the Stage-1 T1b format);
  join_w    candidate selection adds join_w * exp(-boundary), boundary = extra hand-movement cost of entering this
            segment from the previous segment's last hand position (same quantity as R_cont);
  oct_w     candidate selection subtracts oct_w if the melody leaps by an octave at the join (output interval from
            the previous segment's last melody note differs from the source interval by >= 9 semitones);
  lock      melody lock in decoding (each melody onset of E(x) must be played).
Candidates per segment: G samples, best by the rule-based total reward (+ join term)."""
from __future__ import annotations

import numpy as np

from .content import extract
from .data import NB, window_notes
from .evaluate import score_one
from .generate import constraint_for, generate, melody_lock
from .guitar import STANDARD_TUNING, fret_mm
from .rewards.fingering import default_profile, viterbi
from .runner import pool, prompt_cond
from .score import Bar, Tab, TabNote, slice_bars
from .tokenizer import tab_pitch_notes


def segments_of(ps) -> list[dict]:
    """Consecutive non-overlapping 4-bar segments covering the whole piece (last one may be shorter)."""
    segs = []
    for i0 in range(0, len(ps.bars), NB):
        i1 = min(i0 + NB, len(ps.bars))
        bars = slice_bars(ps.bars, i0, i1)
        notes = window_notes(ps.notes, ps.bars, i0, i1)
        segs.append({"i0": i0, "start": ps.bars[i0].start, "bars": bars, "notes": notes, "tempo": ps.tempo,
                     "content": extract(notes, bars)})
    return segs


def _ctx_tab(tab: Tab) -> Tab | None:
    if tab is None or not tab.notes:
        return None
    lb = tab.bars[-1]
    return Tab([TabNote(n.onset - lb.start, n.dur, n.string, n.fret, n.pitch) for n in tab.notes
                if n.onset >= lb.start - 1e-6], [Bar(0.0, lb.length, lb.num, lb.den)], tab.tuning, tab.capo, tab.tempo)


_TOK = None


def _score_job(a):
    global _TOK
    if _TOK is None:
        from .tokenizer import Tokenizer
        _TOK = Tokenizer()
    seg, ids, cond = a
    return score_one(_TOK, seg, ids, cond)


def arrange_songs(model, tok, songs: list[list[dict]], cond: dict | None = None, G: int = 4, fix_capo=True,
                  ctx=False, join_w=0.0, lock=False, bs: int = 64, temperature: float = 1.0, oct_w: float = 0.0,
                  beam: int = 1, lis: dict | None = None):
    """songs: list of segment lists. Returns per song a list of chosen dicts {tab, row, ids, last_pos}.

    beam = 1: greedy (each segment keeps the best of its G candidates given the previous choice).
    beam > 1: beam search over whole-song paths. Every kept path generates G candidates for the next segment
    (conditioned on its own previous bar when ctx), the path score is the sum of segment scores (reward + seam
    terms), and the best `beam` paths survive. Costs beam x the generation of greedy.
    lis: optional listener terms added to each candidate's score (see listener_terms), e.g.
    {"top": 1.0, "sync": 1.0, "npq": 0.3}: + top * melody-on-top share + sync * on-source-onset share - npq * notes/quarter."""
    cond = cond or {}
    hyps: list[list[tuple[float, list]]] = [[(0.0, [])] for _ in songs]  # per song: (score, picks)
    budget = model.cfg.max_len - 450
    for k in range(max(len(s) for s in songs)):
        jobs = []
        for si, segs in enumerate(songs):
            if k >= len(segs):
                continue
            seg = segs[k]
            lk = melody_lock(seg["bars"], seg["content"].melody) if lock else None
            for hi, (_, picks) in enumerate(hyps[si]):
                prev = picks[-1] if picks else None
                ccond = dict(cond)
                if fix_capo and prev is not None and prev["tab"] is not None:
                    ccond["capo"] = str(prev["tab"].capo)
                ctx_tab = _ctx_tab(prev["tab"]) if (ctx and prev is not None) else None
                prompt = tok.encode_prompt(seg["content"], prompt_cond(cond), ctx_tab, None, None)
                if len(prompt) > budget:
                    prompt = tok.encode_prompt(seg["content"], prompt_cond(cond), None, None, None)
                for _ in range(G):
                    jobs.append((si, hi, seg, prompt, constraint_for(tok, seg["bars"], ccond, "full", lk)))
        gens = []
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            gens += generate(model, tok, [j[3] for j in ch], [j[4] for j in ch], temperature=temperature)
        rows = pool().map(_score_job, [(j[2], g, cond) for j, g in zip(jobs, gens)], chunksize=4)
        by_song: dict[int, list] = {}
        for j, g, r in zip(jobs, gens, rows):
            by_song.setdefault(j[0], []).append((j[1], j[2], g, r))
        for si, cands in by_song.items():
            new = []
            for hi, seg, g, r in cands:
                score0, picks = hyps[si][hi]
                prev = picks[-1] if picks else None
                tab, _ = tok.decode_tab(g, seg["bars"], STANDARD_TUNING, seg["tempo"])
                s = r["total"]
                if lis and tab is not None:
                    lt = listener_terms(seg, tab)
                    s += lis.get("top", 0.0) * lt["top"] + lis.get("sync", 0.0) * lt["sync"] - lis.get("npq", 0.0) * lt["npq"]
                fr = viterbi(tab) if tab is not None and tab.notes else None
                if join_w > 0 and fr is not None and prev is not None and prev.get("last_pos") is not None:
                    boundary = max(0.0, viterbi(tab, prev_pos=prev["last_pos"]).cost - fr.cost)
                    s += join_w * float(np.exp(-boundary))
                pairs = _mel_pairs(seg, tab) if tab is not None else []
                if oct_w > 0 and pairs and prev is not None and prev.get("last_mel") is not None:
                    (s1, o1), (s2, o2) = prev["last_mel"], pairs[0]
                    s -= oct_w * float(abs((o2 - o1) - (s2 - s1)) >= 9)
                pick = {"tab": tab, "row": r, "ids": g,
                        "last_mel": pairs[-1] if pairs else (prev or {}).get("last_mel"),
                        "last_pos": fr.positions[-1] if fr is not None and fr.positions else (prev or {}).get("last_pos")}
                new.append((score0 + s, picks + [pick]))
            new.sort(key=lambda h: -h[0])
            hyps[si] = new[:max(1, beam)]
    return [h[0][1] for h in hyps]


def listener_terms(seg: dict, tab: Tab) -> dict:
    """What round-1 listeners rewarded (12-16; 20 clips x 6 raters): the rule system B2 beat us by ~.9 MOS while
    keeping the melody as the top voice, playing ~2/3 of our notes and never leaving the source rhythm.
      top  : share of source melody notes whose onset the output also plays with that pitch class as its HIGHEST note
      sync : share of output onsets that coincide with a source onset (1/12 quarter)
      npq  : output notes per quarter"""
    if tab is None or not tab.notes:
        return {"top": 0.0, "sync": 0.0, "npq": 0.0}
    q = lambda x: round(x * 12)  # noqa: E731
    hi: dict = {}
    for n in tab.notes:
        k = q(n.onset)
        hi[k] = max(hi.get(k, -1), n.pitch)
    mel = seg["content"].melody
    top = sum(1 for m in mel if q(m.onset) in hi and hi[q(m.onset)] % 12 == m.pitch % 12) / max(1, len(mel))
    src = {q(n.onset) for n in seg["notes"]}
    sync = sum(1 for k in hi if k in src) / max(1, len(hi))
    length = sum(b.length for b in seg["bars"]) or 1.0
    return {"top": top, "sync": sync, "npq": len(tab.notes) / length}


def _mel_pairs(seg: dict, tab: Tab) -> list[tuple[int, int]]:
    """(source melody pitch, output melody pitch) for source melody onsets the output melody also has."""
    o = {m.onset: m.pitch for m in extract(tab_pitch_notes(tab), seg["bars"]).melody} if tab.notes else {}
    return [(m.pitch, o[m.onset]) for m in seg["content"].melody if m.onset in o]


def stitch(segs: list[dict], picks: list[dict], tempo: float) -> tuple[Tab, list[float]]:
    """One Tab for the whole song (single capo = the lowest used; frets re-expressed against it)."""
    capos = [p["tab"].capo for p in picks if p["tab"] is not None]
    capo = min(capos) if capos else 0
    notes, bars = [], []
    for seg, p in zip(segs, picks):
        off = seg["start"]
        bars += [Bar(b.start + off, b.length, b.num, b.den) for b in seg["bars"]]
        if p["tab"] is None:
            continue
        shift = p["tab"].capo - capo
        notes += [TabNote(n.onset + off, n.dur, n.string, n.fret + shift, n.pitch) for n in p["tab"].notes]
    return Tab(sorted(notes, key=lambda n: (n.onset, -n.string)), bars, STANDARD_TUNING, capo, tempo), \
        [seg["start"] for seg in segs]


def join_metrics(tab: Tab, seg_starts: list[float], src_mels=None, out_mels=None) -> dict:
    """Hand movement at segment joins vs inside segments (Viterbi path over the stitched tab), plus melody octave
    jumps at joins (output interval differs from the source interval by >= 9 semitones)."""
    hp = default_profile()
    if not tab.notes:
        return {}
    fr = viterbi(tab)
    ons = sorted({n.onset for n in tab.notes})
    seg_of = np.searchsorted(np.array(seg_starts) + 1e-6, np.array(ons), side="right") - 1
    pos = np.array(fr.positions, float)
    disp = np.abs(np.diff(fret_mm(pos.astype(int))))
    speed = np.array(fr.speeds) if fr.speeds else np.zeros(0)
    is_join = seg_of[1:] != seg_of[:-1]
    out = {"n_joins": int(is_join.sum()), "feasible": fr.feasible_rate}
    for name, m in (("join", is_join), ("within", ~is_join)):
        out[f"move_mm_{name}"] = float(disp[m].mean()) if m.any() else None
        out[f"fast_{name}"] = float((speed[m] > hp.v_free).mean()) if m.any() else None
        out[f"big_jump_{name}"] = float((np.abs(np.diff(pos))[m] >= 5).mean()) if m.any() else None  # >= 5 frets
    if src_mels is not None and out_mels is not None:
        # melody octave jumps: consecutive source melody notes whose output notes (same onset) move by an interval
        # differing from the source interval by >= 9 semitones; inside segments vs across a join
        jumps = {"within": [0, 0], "join": [0, 0]}
        prev_last = None
        for k, (sm, om) in enumerate(zip(src_mels, out_mels)):
            o = {m.onset: m.pitch for m in om}
            pairs = [(s.pitch, o[s.onset]) for s in sm if s.onset in o]
            for (s1, o1), (s2, o2) in zip(pairs, pairs[1:]):
                jumps["within"][1] += 1
                jumps["within"][0] += abs((o2 - o1) - (s2 - s1)) >= 9
            if pairs and prev_last is not None and prev_last[0] == k - 1:
                (s1, o1), (s2, o2) = prev_last[1], pairs[0]
                jumps["join"][1] += 1
                jumps["join"][0] += abs((o2 - o1) - (s2 - s1)) >= 9
            if pairs:
                prev_last = (k, pairs[-1])
        for name, (a, n) in jumps.items():
            out[f"octave_jump_{name}"] = a / n if n else None
    return out


def song_report(segs, picks, tempo) -> dict:
    tab, starts = stitch(segs, picks, tempo)
    out_mels = []
    for seg, p in zip(segs, picks):
        out_mels.append(extract(tab_pitch_notes(p["tab"]), seg["bars"]).melody if p["tab"] is not None else [])
    rep = join_metrics(tab, starts, [s["content"].melody for s in segs], out_mels)
    caps = [p["tab"].capo for p in picks if p["tab"] is not None]
    rep["capo_changes"] = int(sum(a != b for a, b in zip(caps, caps[1:])))
    rows = [p["row"] for p in picks if p["row"].get("gate") == 1.0]
    for k in ("MA", "CA", "CC", "base", "D"):
        rep[k] = float(np.mean([r[k] for r in rows])) if rows else 0.0
    rep["gate"] = len(rows) / max(len(picks), 1)
    return rep


def write_midi(tab: Tab, path: str, program: int = 24):
    """Stitched tab -> MIDI (nylon guitar) for listening / audio rendering."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=tab.tempo)
    inst = pretty_midi.Instrument(program=program, name="Guitar")
    spq = 60.0 / tab.tempo
    for n in tab.notes:
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=int(n.pitch), start=n.onset * spq,
                                           end=(n.onset + max(n.dur, 1 / 12)) * spq))
    pm.instruments.append(inst)
    pm.write(path)
