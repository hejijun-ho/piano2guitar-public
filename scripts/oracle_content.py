"""Ceiling experiment: how much would a better piano -> content extractor help?
Feed the final model POP909 human annotations instead of E's output (human MELODY track and/or expert chord labels),
and score every output against BOTH references (E's content and the human content).

Inputs (per test segment):  E      = E(x) (skyline melody + template/Viterbi chords; what the system uses)
                            Hmel   = human melody + E chords
                            Hchord = E melody + human chords
                            H      = human melody + human chords (an oracle extractor)
Metrics: MA (strict melody F1, best transposition) and CA (per-beat chord accuracy, best transposition) vs E and vs
human references, PR (playability). Also reports how well E agrees with the human annotation on the same segments.
"""
import argparse
import json
import random
import sys
from bisect import bisect_right

import numpy as np

sys.path.insert(0, ".")
from p2g.content import Content, chord_index, chord_of, extract  # noqa: E402
from p2g.data import window_notes  # noqa: E402
from p2g.evaluate import chord_accuracy, sample_meta  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.rewards.fingering import viterbi  # noqa: E402
from p2g.rewards.melody import melody_f1_cover, melody_f1_strict  # noqa: E402
from p2g.runner import load_model, load_split, run  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402


def gt_label(chords, t):
    i = bisect_right([c[0] for c in chords], t + 1e-6) - 1
    if i < 0 or chords[i][1] is None:
        return 0
    return chord_index(chords[i][1], chords[i][2])


def human_parts(x, songs):
    ps = songs[x["id"]]
    mel = window_notes(ps.melody_track, ps.bars, x["i0"], x["i0"] + 4)
    mel = sorted({m.onset: m for m in sorted(mel, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)
    chords = [gt_label(x["gt_chords"], s) for s, _ in x["content"].beats]
    return mel, chords


def score(tok, x, g, refs):
    _, bars, tuning, tempo = sample_meta(x)
    tab, _ = tok.decode_tab(g, bars, tuning, tempo)
    if tab is None or not tab.notes:
        return None
    out_c = extract(tab_pitch_notes(tab), bars)
    r = {"PR": viterbi(tab).feasible_rate, "npb": len(tab.notes) / max(len(x["content"].beats), 1)}
    for name, ref in refs.items():
        r[f"MA_{name}"] = melody_f1_strict(ref.melody, out_c.melody)[0] if ref.melody else None
        r[f"MAc_{name}"] = melody_f1_cover(ref.melody, out_c.melody)[0] if ref.melody else None
        r[f"CA_{name}"] = max(chord_accuracy(ref, out_c, t) for t in range(12)) if any(ref.chords) else None
    return r


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/fin_simple_nokl/best.pt")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--G", type=int, default=4)
ap.add_argument("--melody_ckpt", default=None, help="learned melody extractor -> extra input variant 'L'")
ap.add_argument("--melody_thr", type=float, default=None, help="override the extractor threshold (deployment: .08)")
ap.add_argument("--chord_ckpt", default=None,
                help="learned chord recogniser (p2g/chord_model.py) -> extra inputs 'Lc' (E melody + learned chords) "
                     "and, with --melody_ckpt, 'LLc' (learned melody + learned chords)")
ap.add_argument("--lock", action="store_true", help="melody lock on the input melody (all variants)")
ap.add_argument("--out", default="results/oracle_content.json")
args = ap.parse_args()

tok = Tokenizer()
model, _ = load_model(args.ckpt)
test = load_split("pop909", "test")
paths = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
songs = {sid: parse_pop909(*paths[sid]) for sid in {x["id"] for x in test}}
cand = [x for x in test if len(human_parts(x, songs)[0]) >= 4]
xs = random.Random(7).sample(cand, min(args.n, len(cand)))

contents = {}
for x in xs:
    E = x["content"]
    hm, hc = human_parts(x, songs)
    contents[id(x)] = {"E": E, "Hmel": Content(hm, E.beats, E.chords, E.bars, E.bass),
                       "Hchord": Content(E.melody, E.beats, hc, E.bars, E.bass),
                       "H": Content(hm, E.beats, hc, E.bars, E.bass)}

inputs = ["E", "Hmel", "Hchord", "H"]
if args.melody_ckpt:
    from p2g.melody_model import MelodyExtractor
    mx = MelodyExtractor(args.melody_ckpt)
    if args.melody_thr is not None:
        mx.thr = args.melody_thr
    learned = mx([(x["notes"], x["bars"]) for x in xs])
    for x, lm in zip(xs, learned):
        contents[id(x)]["L"] = extract(x["notes"], x["bars"], melody=lm)
    inputs.append("L")

if args.chord_ckpt:
    from p2g.chord_model import ChordExtractor
    from p2g.content import beat_grid
    cx = ChordExtractor(args.chord_ckpt)
    song_ch = {}
    for sid in {x["id"] for x in xs}:
        ps = songs[sid]
        song_ch[sid] = dict(zip([round(b[0], 4) for b in beat_grid(ps.bars)], cx(ps.notes, ps.bars)))
    miss = nb = 0
    for x in xs:
        c = contents[id(x)]
        E = c["E"]
        base = songs[x["id"]].bars[x["i0"]].start  # window times are relative to its first bar
        keys = [round(s0 + base, 4) for s0, _ in E.beats]
        miss += sum(k not in song_ch[x["id"]] for k in keys)
        nb += len(keys)
        lc = [song_ch[x["id"]].get(k, ch) for k, ch in zip(keys, E.chords)]
        c["Lc"] = Content(E.melody, E.beats, lc, E.bars, E.bass)
        if "L" in c:
            c["LLc"] = Content(c["L"].melody, E.beats, lc, E.bars, E.bass)
    print(f"learned chords: {miss}/{nb} window beats not found on the song beat grid (fell back to E)", flush=True)
    inputs += ["Lc"] + (["LLc"] if "L" in inputs else [])

# agreement of E with the human annotation on these segments
agree_m, agree_root, agree_full = [], [], []
for x in xs:
    E, H = contents[id(x)]["E"], contents[id(x)]["H"]
    agree_m.append(melody_f1_strict(H.melody, E.melody, 0)[0])
    for a, b in zip(E.chords, H.chords):
        if b:
            agree_root.append(chord_of(a)[0] == chord_of(b)[0])
            agree_full.append(a == b)
out = {"n_segments": len(xs), "G": args.G,
       "E_vs_human": {"melody_F1": round(float(np.mean(agree_m)), 3), "chord_root": round(float(np.mean(agree_root)), 3),
                      "chord_full": round(float(np.mean(agree_full)), 3)}}

if "Lc" in inputs:
    cr, cf = [], []
    for x in xs:
        for a, b in zip(contents[id(x)]["Lc"].chords, contents[id(x)]["H"].chords):
            if b:
                cr.append(chord_of(a)[0] == chord_of(b)[0])
                cf.append(a == b)
    out["Lc_vs_human"] = {"chord_root": round(float(np.mean(cr)), 3), "chord_full": round(float(np.mean(cf)), 3)}
if "L" in inputs:
    lm_f, lr_, lc = [], [], []
    for x in xs:
        L, H = contents[id(x)]["L"], contents[id(x)]["H"]
        lm_f.append(melody_f1_strict(H.melody, L.melody, 0)[0])
        for a, b in zip(L.chords, H.chords):
            if b:
                lr_.append(chord_of(a)[0] == chord_of(b)[0])
                lc.append(a == b)
    out["L_vs_human"] = {"melody_F1": round(float(np.mean(lm_f)), 3), "chord_root": round(float(np.mean(lr_)), 3),
                         "chord_full": round(float(np.mean(lc)), 3)}
for inp in inputs:
    samples = [dict(x, content=contents[id(x)][inp]) for x in xs]
    _, _, gens = run(model, tok, samples, [{}] * len(samples), mode="full", G=args.G, lock=args.lock)
    rows = []
    for i, x in enumerate(xs):
        refs = {"E": contents[id(x)]["E"], "human": contents[id(x)]["H"]}
        for g in gens[i * args.G:(i + 1) * args.G]:
            r = score(tok, x, g, refs)
            rows.append(r if r else {"PR": 0.0, "npb": 0.0, "MA_E": 0.0, "CA_E": 0.0, "MA_human": 0.0, "CA_human": 0.0,
                                     "MAc_E": 0.0, "MAc_human": 0.0})
    out[inp] = {k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 3)
                for k in ("MA_E", "MA_human", "MAc_human", "CA_E", "CA_human", "PR", "npb")}
    print(inp, out[inp], flush=True)
print(json.dumps(out, indent=1))
json.dump(out, open(args.out, "w"), indent=1)
