"""Full-song evaluation: does stitching 4-bar segments produce seams? Compares joining strategies on whole POP909
test songs (hand movement / fast moves / big jumps at joins vs inside segments, capo changes, melody octave jumps,
content metrics), with real GAPS pieces cut the same way as the human reference. -> results/join_eval.json"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import os  # noqa: E402

from p2g.arrange import arrange_songs, join_metrics, segments_of, song_report, stitch, write_midi  # noqa: E402
from p2g.musicxml_tab import tab_to_musicxml  # noqa: E402
from p2g.data import NB  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.runner import load_model, load_split  # noqa: E402
from p2g.score import Bar, Tab, TabNote  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

MODES = {"indep": dict(fix_capo=False, ctx=False, join_w=0.0), "fixcapo": dict(fix_capo=True, ctx=False, join_w=0.0),
         "join": dict(fix_capo=True, ctx=False, join_w=1.0), "ctx": dict(fix_capo=True, ctx=True, join_w=0.0),
         "ctx_join": dict(fix_capo=True, ctx=True, join_w=1.0),
         "oct": dict(fix_capo=True, ctx=False, join_w=0.0, oct_w=0.5),
         "join_oct": dict(fix_capo=True, ctx=False, join_w=1.0, oct_w=0.5),
         "ctx_oct": dict(fix_capo=True, ctx=True, join_w=0.0, oct_w=0.5),
         "ctx_join_oct": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=0.5),
         # stronger selection terms (round-3 seam regression of fin_nokl3k)
         "ctx_join_oct1": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0),
         "ctx_join2_oct1": dict(fix_capo=True, ctx=True, join_w=2.0, oct_w=1.0),
         "ctx_join2_oct1_g8": dict(fix_capo=True, ctx=True, join_w=2.0, oct_w=1.0, G=8),
         # beam search over whole-song paths (p2g/arrange.py arrange_songs beam); g8 = same generation budget as beam 2
         "ctx_join_oct1_g8": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, G=8),
         "ctx_join_oct1_b2": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=2),
         "ctx_join_oct1_b4": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=4),
         # beam x more candidates (12-13: beam 4 fixes seams, oct-jump at joins .261 -> .167 < within .241, but per-
         # segment CA .880 vs G8 .896: more candidates per hypothesis should recover it)
         "ctx_join_oct1_b2g8": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=2, G=8),
         "ctx_join_oct1_b4g8": dict(fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=4, G=8)}


def mean_report(reps):
    keys = sorted({k for r in reps for k in r})
    out = {}
    for k in keys:
        v = [r[k] for r in reps if r.get(k) is not None]
        out[k] = round(float(np.mean(v)), 4) if v else None
    return out


def gaps_reference():
    by = {}
    for x in load_split("gaps", "test"):
        by.setdefault(x["id"], []).append(x)
    reps = []
    for ws in by.values():
        ws.sort(key=lambda x: x["i0"])
        if len(ws) < 3 or any(b["i0"] - a["i0"] != NB for a, b in zip(ws, ws[1:])):
            continue
        notes, bars, starts, off = [], [], [], 0.0
        for w in ws:
            t = w["tab"]
            starts.append(off)
            bars += [Bar(b.start + off, b.length, b.num, b.den) for b in t.bars]
            notes += [TabNote(n.onset + off, n.dur, n.string, n.fret, n.pitch) for n in t.notes]
            off += sum(b.length for b in t.bars)
        t0 = ws[0]["tab"]
        reps.append(join_metrics(Tab(notes, bars, t0.tuning, t0.capo, t0.tempo), starts))
    return mean_report(reps), len(reps)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/fin_simple_nokl/best.pt")
ap.add_argument("--n_songs", type=int, default=40)
ap.add_argument("--G", type=int, default=4)
ap.add_argument("--modes", default=",".join(MODES))
ap.add_argument("--diff", default=None)
ap.add_argument("--tag", default="", help="suffix of the results json")
args = ap.parse_args()

tok = Tokenizer()
model, _ = load_model(args.ckpt)
items = list(pop909_items("test"))[:args.n_songs]
scores = [parse_pop909(mid, csv) for _, mid, csv in items]
songs = [segments_of(ps) for ps in scores]
cond = {"diff": args.diff} if args.diff else {}
ref, n_ref = gaps_reference()
out = {"n_songs": len(songs), "n_segments": sum(len(s) for s in songs), "G": args.G, "cond": cond,
       "gaps_real": ref, "gaps_real_pieces": n_ref}
print("gaps_real", ref, flush=True)
for mode in args.modes.split(","):
    kw = dict(MODES[mode])
    picks = arrange_songs(model, tok, songs, cond, G=kw.pop("G", args.G), **kw)
    reps = [song_report(segs, p, ps.tempo) for segs, p, ps in zip(songs, picks, scores)]
    os.makedirs("results/demo", exist_ok=True)
    for (sid, _, _), segs, p, ps in list(zip(items, songs, picks, scores))[:2]:  # demo outputs (first 2 songs)
        tab, _ = stitch(segs, p, ps.tempo)
        tag = f"{sid:03d}_{mode}{'_' + args.diff if args.diff else ''}"
        open(f"results/demo/{tag}.musicxml", "w").write(tab_to_musicxml(tab, f"POP909 {sid:03d} ({mode})"))
        write_midi(tab, f"results/demo/{tag}.mid")
    out[mode] = mean_report(reps)
    print(mode, out[mode], flush=True)
    json.dump(out, open(f"results/join_eval{'_' + args.diff if args.diff else ''}{args.tag}.json", "w"), indent=1)
