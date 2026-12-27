"""Compare arranger checkpoints on the round-2 clip features (12-18), and render their survey-song clips for the demo.

Same protocol as build_round2.py: bars 16-31 of each song arranged with previous-bar context, beam 2 x G 8, oct 1.0,
re-rank weights W = round 2's choice; features over the played window (bars 4-11 of the chunk): notes per clip, top
line vs annotated melody (top_f1), share of onsets on source onsets (sync), notes/quarter, same-onset pitch-class
doublings per quarter (p2g.rewards.voicing), and round 1's predicted overall. Songs: the 8 tuning songs and the 5
round-1 survey songs.
    python listening_test/compare_ckpts.py --ckpts tmeldq5_llc llc_lis3 llc_lisv llc_lisv2 --out results/compare_ckpts.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.arrange import arrange_songs, listener_terms, segments_of, stitch  # noqa: E402
from p2g.baselines import arrange as rule_arrange  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.rewards.voicing import doubling_density  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", nargs="+", required=True)
ap.add_argument("--key", default="ls_round2/private/key_round2.json")
ap.add_argument("--out", default="results/compare_ckpts.json")
ap.add_argument("--clips", default="ls_round2/demo_clips")
args = ap.parse_args()
os.makedirs(args.clips, exist_ok=True)

key = json.load(open(args.key))
W = key["chosen"][1]
tune = key["tune_songs"]
survey = sorted({c["sid"] for c in key["clips"].values() if c["role"] == "mos"})
by_sid = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
tok = Tokenizer()
B0, NBAR, CLIP = 16, 16, (4, 12)


def chunk_segments(ps):  # identical to build_round2
    segs = segments_of(ps)
    sub = segs[B0 // 4:B0 // 4 + NBAR // 4]
    base = sub[0]["start"]
    for s in sub:
        s["start"] = s["start"] - base
    return sub


def features(segs, tabs):
    lo, hi = CLIP[0] // 4, CLIP[1] // 4
    lt = [listener_terms(s, t) for s, t in zip(segs[lo:hi], tabs[lo:hi])]
    n = sum(len(t.notes) if t is not None else 0 for t in tabs[lo:hi])
    f1, dbl = [], []
    for s, t in zip(segs[lo:hi], tabs[lo:hi]):
        if t is None or not t.notes:
            f1.append(0.0)
            continue
        dbl.append(doubling_density(t))
        top = {}
        for x in t.notes:
            top[round(x.onset * 12)] = max(top.get(round(x.onset * 12), -1), x.pitch)
        mel = {(round(m.onset * 12), m.pitch % 12) for m in s["content"].melody}
        out = {(k, p % 12) for k, p in top.items()}
        f1.append(2 * len(mel & out) / max(1, len(mel) + len(out)))
    top_f1 = float(np.mean(f1))
    return {"n": n, "top_f1": round(top_f1, 3), "sync": round(float(np.mean([x["sync"] for x in lt])), 3),
            "npq": round(float(np.mean([x["npq"] for x in lt])), 3), "dbl": round(float(np.mean(dbl)), 3) if dbl else 0.0,
            "pred_overall": round(2.88 + 1.65 * top_f1 - 0.008 * n, 3)}


def mean(rows):
    return {f: round(float(np.mean([r[f] for r in rows])), 3) for f in rows[0]}


res = {"W": W, "tune_songs": tune, "survey_songs": survey, "systems": {}}
songs = {sid: parse_pop909(*by_sid[sid]) for sid in tune + survey}
segs = {sid: chunk_segments(ps) for sid, ps in songs.items()}
rows = {sid: features(segs[sid], [rule_arrange(x, use_shapes=True) for x in segs[sid]]) for sid in songs}
res["systems"]["b2"] = {"tune": mean([rows[s] for s in tune]), "survey": mean([rows[s] for s in survey]), "songs": rows}
print("b2", res["systems"]["b2"]["tune"], res["systems"]["b2"]["survey"], flush=True)
for ck in args.ckpts:
    model = e2e.get_model(f"runs/{ck}/best.pt")
    rows = {}
    for sid, ps in songs.items():  # one song at a time (memory cap)
        pk = arrange_songs(model, tok, [[dict(x) for x in segs[sid]]], {}, G=8, fix_capo=True, ctx=True, join_w=1.0,
                           oct_w=1.0, beam=2, lis=W)[0]
        tabs = [p["tab"] for p in pk]
        rows[sid] = features(segs[sid], tabs)
        if sid in survey:
            spq = 60.0 / ps.tempo
            tab, _ = stitch(segs[sid], pk, segs[sid][0]["tempo"])
            m, w = os.path.join(args.clips, f"{sid:03d}_{ck}.mid"), os.path.join(args.clips, f"{sid:03d}_{ck}.wav")
            e2e.write_tab_midi(tab, m, lambda q: q * spq)
            e2e.render(m, w)
            e2e.to_mp3(w, w[:-4] + ".mp3", CLIP[0] * 4 * spq, (CLIP[1] - CLIP[0]) * 4 * spq)
    res["systems"][ck] = {"tune": mean([rows[s] for s in tune]), "survey": mean([rows[s] for s in survey]), "songs": rows}
    print(ck, res["systems"][ck]["tune"], res["systems"][ck]["survey"], flush=True)
    e2e._MODEL.clear()
json.dump(res, open(args.out, "w"), indent=1)
