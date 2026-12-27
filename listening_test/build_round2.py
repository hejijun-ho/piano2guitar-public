"""Round-2 listening test stimuli (12-16), designed from round 1's results.

Round 1 (6 raters): B2 3.83 > B1 3.20 > Ours 2.93 MOS; across the 20 clips the overall rating rose with how often the
melody was the top voice (r +.36; +.47 with "melody clear") and fell with note count (r -.38; -.47 with "natural
guitar"); B2 stays on the source rhythm (100% of onsets), Ours 89%. So the new system re-ranks its candidates toward
melody-on-top / source rhythm / fewer notes (arrange.listener_terms). Round 2 asks whether listeners hear that as an
improvement, against round 1's own clips:
  mos  (5 round-1 songs): piano reference (r1 clip) + old Ours (r1 clip) + new Ours + B2 (r1 clip)
       [+ new Ours from the piano AUDIO on 2 songs]; per clip: melody / harmony / natural guitar / overall, 1-5
  pair (2 songs): new Ours beginner vs advanced -> which sounds simpler; plus one identical pair (attention check)

Step 1 picks the listener weights on 8 OTHER test songs (no survey song), by round 1's fit
  predicted overall = 2.88 + 1.65 * top_mel - 0.008 * notes_per_clip      (clip = 8 bars = 32 quarters)
under two guards: notes/quarter at least 0.6 x B2's (no gutting), source-melody F1 of the top line not lower than
base - 0.02. The weights, the table and every clip's features go to the private key.
    python listening_test/build_round2.py --r1_key listening_test/private/key.json --r1_audio ls_r1/audio
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import pretty_midi  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.arrange import arrange_songs, listener_terms, segments_of, stitch  # noqa: E402
from p2g.baselines import arrange as rule_arrange  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--r1_key", required=True)
ap.add_argument("--r1_audio", required=True)
ap.add_argument("--out", default="ls_round2/site")
ap.add_argument("--private", default="ls_round2/private")
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--melody_thr", type=float, default=0.08)
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--beam", type=int, default=2)
ap.add_argument("--oct", type=float, default=1.0)
ap.add_argument("--audio_beats", default="track_refine_smooth")
ap.add_argument("--n_tune", type=int, default=8)
ap.add_argument("--audio_songs", type=int, default=2)
ap.add_argument("--pair_songs", type=int, default=2)
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
work = os.path.join(args.private, "work")
os.makedirs(work, exist_ok=True)

r1 = json.load(open(args.r1_key))["clips"]
mos_sids = sorted({c["sid"] for c in r1.values() if c["role"] == "mos" and c["system"] != "catch"})
r1_sids = {c["sid"] for c in r1.values()}
items = list(pop909_items("test"))
by_sid = {sid: (mid, csv) for sid, mid, csv in items}
tok = Tokenizer()
model = e2e.get_model(args.ckpt)
B0, NBAR = 16, 16
CLIP = (4, 12)  # bars of the chunk that are played, as in round 1
GRID = [("base", None), ("a", {"top": 1, "sync": 1, "npq": .3}), ("b", {"top": 2, "sync": 2, "npq": .6}),
        ("c", {"top": 3, "sync": 3, "npq": 1.2}), ("d", {"top": 2, "sync": 2, "npq": 1.5})]


def cid(*parts) -> str:
    return hashlib.sha1(("r2|" + "|".join(map(str, parts))).encode()).hexdigest()[:12]


def chunk_segments(ps):  # identical to round 1
    segs = segments_of(ps)
    k0 = B0 // 4
    sub = segs[k0:k0 + NBAR // 4]
    base = sub[0]["start"]
    for s in sub:
        s["start"] = s["start"] - base
    return sub


def chunk_piano_midi(ps, mid_path, out_mid):  # identical to round 1
    pm = pretty_midi.PrettyMIDI(mid_path)
    spq = 60.0 / ps.tempo
    t0, t1 = ps.bars[B0].start * spq, (ps.bars[B0 + NBAR - 1].start + ps.bars[B0 + NBAR - 1].length) * spq
    out = pretty_midi.PrettyMIDI(initial_tempo=ps.tempo)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    names = {i.name.upper() for i in pm.instruments}
    pop = {"MELODY", "BRIDGE", "PIANO"} & names
    for i in pm.instruments:
        if i.is_drum or (pop and i.name.upper() not in pop):
            continue
        for n in i.notes:
            if t0 - 1e-3 <= n.start < t1:
                inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start - t0, min(n.end, t1 + 1.0) - t0))
    out.instruments.append(inst)
    out.write(out_mid)


def features(segs, tabs) -> dict:
    """Clip-window features (bars CLIP of the chunk): listener terms per segment, notes, top-line melody F1."""
    lo, hi = CLIP[0] // 4, CLIP[1] // 4
    lt = [listener_terms(s, t) for s, t in zip(segs[lo:hi], tabs[lo:hi])]
    n = sum(len(t.notes) if t is not None else 0 for t in tabs[lo:hi])
    f1 = []
    for s, t in zip(segs[lo:hi], tabs[lo:hi]):
        if t is None or not t.notes:
            f1.append(0.0)
            continue
        top = {}
        for x in t.notes:
            top[round(x.onset * 12)] = max(top.get(round(x.onset * 12), -1), x.pitch)
        mel = {(round(m.onset * 12), m.pitch % 12) for m in s["content"].melody}
        out = {(k, p % 12) for k, p in top.items()}
        tp = len(mel & out)
        f1.append(2 * tp / max(1, len(mel) + len(out)))
    top_f1 = float(np.mean(f1))
    return {"top": round(float(np.mean([x["top"] for x in lt])), 3), "sync": round(float(np.mean([x["sync"] for x in lt])), 3),
            "npq": round(float(np.mean([x["npq"] for x in lt])), 3), "n": n, "top_f1": round(top_f1, 3),
            "pred_overall": round(2.88 + 1.65 * top_f1 - 0.008 * n, 2)}


def ours_tabs(segs_list, cond=None, lis=None):
    picks = arrange_songs(model, tok, segs_list, cond or {}, G=args.G, fix_capo=True, ctx=True, join_w=1.0,
                          oct_w=args.oct, beam=args.beam, lis=lis)
    return [[p["tab"] for p in pk] for pk in picks], picks


# ---- step 1: pick listener weights on other songs ----
tune = [sid for sid, _, _ in items if sid not in r1_sids][:args.n_tune]
tsegs = [chunk_segments(parse_pop909(*by_sid[sid])) for sid in tune]
table = {"b2": [features(s, [rule_arrange(x, use_shapes=True) for x in s]) for s in tsegs]}
for name, w in GRID:
    table[name] = [features(s, ours_tabs([[dict(x) for x in s]], lis=w)[0][0]) for s in tsegs]  # one song at a time (memory cap)
summ = {k: {f: round(float(np.mean([r[f] for r in v])), 3) for f in v[0]} for k, v in table.items()}
for k, v in summ.items():
    print("tune", k, v, flush=True)
ok = [(name, w) for name, w in GRID if summ[name]["npq"] >= 0.6 * summ["b2"]["npq"]
      and summ[name]["top_f1"] >= summ["base"]["top_f1"] - 0.02]
choice, W = max(ok, key=lambda nw: summ[nw[0]]["pred_overall"])
print("chosen", choice, W, flush=True)

# ---- step 2: survey clips ----
public, private = {"songs": []}, {"clips": {}, "songs": [], "tune_songs": tune, "tune": summ, "chosen": [choice, W]}


def put(wav, name, sid, role, t0, t1, feats=None):
    c = cid(name, sid, role)
    e2e.to_mp3(wav, os.path.join(args.out, "audio", c + ".mp3"), t0, t1 - t0)
    private["clips"][c] = {"sid": sid, "system": name, "role": role, "features": feats}
    return c


def render_tab(tab, sec, name):
    m, w = os.path.join(work, name + ".mid"), os.path.join(work, name + ".wav")
    e2e.write_tab_midi(tab, m, sec)
    e2e.render(m, w)
    return w


pair_sids = mos_sids[:args.pair_songs]
for i, sid in enumerate(mos_sids):
    mid, csv = by_sid[sid]
    ps = parse_pop909(mid, csv)
    spq = 60.0 / ps.tempo
    sec = lambda q: q * spq  # noqa: E731
    t0, t1 = CLIP[0] * 4 * spq, CLIP[1] * 4 * spq
    tag = f"{sid:03d}"
    segs = chunk_segments(ps)
    entry = {"song": cid("song", sid), "role": "mos", "clips": []}
    feats = {"b2": features(segs, [rule_arrange(x, use_shapes=True) for x in segs])}
    tabs, picks = ours_tabs([[dict(x) for x in segs]], lis=W)
    feats["ours_new"] = features(segs, tabs[0])
    base_tabs, _ = ours_tabs([[dict(x) for x in segs]], lis=None)
    feats["ours_base_now"] = features(segs, base_tabs[0])  # current default without listener terms (not played)
    w = render_tab(stitch(segs, picks[0], segs[0]["tempo"])[0], sec, f"{tag}_new")
    entry["clips"].append(put(w, "ours_new", sid, "mos", t0, t1, feats["ours_new"]))
    if i >= len(mos_sids) - args.audio_songs:  # new system from the piano AUDIO of the same chunk
        pmid, pwav = os.path.join(work, f"{tag}_piano.mid"), os.path.join(work, f"{tag}_piano.wav")
        chunk_piano_midi(ps, mid, pmid)
        e2e.render(pmid, pwav, program=0)
        aps, info = e2e.load_input(pwav, beats=args.audio_beats, chord_ckpt=args.chord_ckpt)
        atab = e2e.arrange_score(aps, args.ckpt, {}, G=args.G, chord_ckpt=args.chord_ckpt, melody_ckpt=args.melody_ckpt,
                                 melody_thr=args.melody_thr, beam=args.beam, oct_w=args.oct, lis=W)[0]
        w = render_tab(atab, e2e.seconds_of(aps, info), f"{tag}_audio_new")
        entry["clips"].append(put(w, "ours_audio_new", sid, "mos", t0, t1))
    for old, c in r1.items():  # round-1 clips, byte for byte: piano reference, old Ours, B2
        if c["sid"] == sid and c["role"] == "mos" and c["system"] in ("piano", "ours", "b2"):
            shutil.copy(os.path.join(args.r1_audio, old + ".mp3"), os.path.join(args.out, "audio", old + ".mp3"))
            private["clips"][old] = {"sid": sid, "system": c["system"] + ("_old" if c["system"] == "ours" else ""),
                                     "role": "mos", "round1_clip": True, "features": feats.get(c["system"])}
            if c["system"] == "piano":
                entry["reference"] = old
            else:
                entry["clips"].append(old)
    public["songs"].append(entry)
    private["songs"].append({"sid": sid, "role": "mos", "tempo": ps.tempo, "features": feats})
    print(f"song {sid}:", json.dumps(feats), flush=True)
    if sid in pair_sids:  # beginner vs advanced, same listener weights; level-specific density weight
        pe = {"song": cid("pair", sid), "role": "pair", "clips": []}
        for lv, npq in (("beg", W["npq"] * 2 if W else 1.0), ("adv", 0.0)):
            wl = dict(W or {"top": 0, "sync": 0}, npq=npq)
            ltabs, lp = ours_tabs([[dict(x) for x in segs]], cond={"diff": lv}, lis=wl)
            w = render_tab(stitch(segs, lp[0], segs[0]["tempo"])[0], sec, f"{tag}_{lv}")
            pe["clips"].append(put(w, f"new_{lv}", sid, "pair", t0, t1, features(segs, ltabs[0])))
        public["songs"].append(pe)
        private["songs"].append({"sid": sid, "role": "pair"})
        print(f"pair {sid}:", [private["clips"][c]["features"] for c in pe["clips"]], flush=True)

# attention check: the same clip twice (answer should be "about the same")
same = public["songs"][0]["clips"][0]
public["songs"].append({"song": cid("same", 0), "role": "pair", "clips": [same, same], "check": True})
private["songs"].append({"role": "pair_check", "clip": same})

json.dump(public, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
json.dump(private, open(os.path.join(args.private, "key_round2.json"), "w"), indent=1)
print("clips:", len(private["clips"]), "\n### ROUND2 DONE", flush=True)
