"""Does reducing the piano first make melody / chord extraction cleaner? (no training; p2g/reduce.py levels)

    python scripts/reduce_extract.py --split dev --out results/reduce_extract_dev.json

For every POP909 song of the split: reduce the whole piano at each level, run the rule extractor E (skyline melody +
template chords, per 4-bar segment) and the deployed learned extractors (melody ext5bp @ .08 per segment, chord
recogniser per song), and score against the POP909 human labels: melody F1 (onset tolerance 1/8 beat, pitch class,
e2e.tol_f1) and chord accuracy per beat (exact 0-48 index). Also the share of notes kept.
"""
import argparse
import json
import os
import sys
from bisect import bisect_right

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p2g import e2e  # noqa: E402
from p2g.arrange import segments_of  # noqa: E402
from p2g.content import beat_grid, chord_index  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.reduce import LEVELS, reduce_notes  # noqa: E402
from p2g.score import PianoScore, PNote  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=0, help="0 = all songs of the split")
ap.add_argument("--levels", default=",".join(LEVELS))
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--out", default="results/reduce_extract_dev.json")
args = ap.parse_args()

from p2g.chord_model import ChordExtractor  # noqa: E402
from p2g.melody_model import MelodyExtractor  # noqa: E402
MX = MelodyExtractor(args.melody_ckpt, device=e2e.device())
MX.thr = 0.08
CX = ChordExtractor(args.chord_ckpt, device=e2e.device())


def gt(chords, t):
    i = bisect_right([c[0] for c in chords], t + 1e-6) - 1
    return None if i < 0 or chords[i][1] is None else chord_index(chords[i][1], chords[i][2])


def mel_f(ref, est):
    hm = sorted({m.onset: m for m in sorted(ref, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)
    est = sorted({round(m.onset, 3): m for m in sorted(est, key=lambda m: m.pitch)}.values(), key=lambda m: m.onset)
    return float(e2e.tol_f1(hm, est, 0.125)) if hm and est else 0.0


levels = args.levels.split(",")
rows = []
items = list(pop909_items(args.split))[: args.n or None]
for sid, mid, csv in items:
    ps = parse_pop909(mid, csv)
    if not ps.melody_track or not ps.chords:
        continue
    starts = [b[0] for b in beat_grid(ps.bars)]
    row = {"sid": sid, "notes": len(ps.notes)}
    for lv in levels:
        rn = reduce_notes(ps.notes, lv, ps.bars)
        rs = PianoScore(rn, ps.bars, ps.tempo, [], [], ps.meta)
        segs = segments_of(rs)
        lm = MX([(s["notes"], s["bars"]) for s in segs])
        mel_rule = [PNote(m.onset + s["start"], m.dur, m.pitch) for s in segs for m in s["content"].melody]
        mel_lrn = [PNote(m.onset + s["start"], m.dur, m.pitch) for s, ms in zip(segs, lm) for m in ms]
        rule_ch = {}
        for s in segs:
            c = s["content"]
            for (b0, _), ch in zip(c.beats, c.chords):
                rule_ch[round(b0 + s["start"], 4)] = ch
        lch = CX(rn, ps.bars)
        hit_r = hit_l = tot = 0
        for k, t in enumerate(starts):
            g = gt(ps.chords, t + 0.5)
            if g is None:
                continue
            tot += 1
            hit_r += rule_ch.get(round(t, 4)) == g
            hit_l += k < len(lch) and lch[k] == g
        row[lv] = {"kept": round(len(rn) / len(ps.notes), 3), "mel_rule": round(mel_f(ps.melody_track, mel_rule), 4),
                   "mel_learned": round(mel_f(ps.melody_track, mel_lrn), 4),
                   "chord_rule": round(hit_r / tot, 4) if tot else None, "chord_learned": round(hit_l / tot, 4) if tot else None}
    rows.append(row)
    print(sid, json.dumps({lv: row[lv] for lv in levels}), flush=True)

summ = {}
for lv in levels:
    s = {}
    for k in ("kept", "mel_rule", "mel_learned", "chord_rule", "chord_learned"):
        v = np.array([r[lv][k] for r in rows if r[lv][k] is not None])
        d = v - np.array([r["none"][k] for r in rows if r[lv][k] is not None]) if lv != "none" else None
        s[k] = round(float(v.mean()), 4)
        if d is not None and k != "kept":
            s[k + "_diff"] = [round(float(d.mean()), 4), round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4)]
    summ[lv] = s
json.dump({"args": vars(args), "n_songs": len(rows), "summary": summ, "rows": rows}, open(args.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
