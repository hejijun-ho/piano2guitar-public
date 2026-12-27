"""Talk demo clips (12-20): the chorus of 6 held-out POP909 test songs, as piano, as the listening-test best system
(llc_lis3) and as the objective-metric best system (tmeldq5_llc).

Protocol = round-2 listening test (listening_test/build_round2.py, compare_ckpts.py): 4-bar segments, content from the
rule extractor E, previous-bar context, beam 2 x G 8, oct 1.0, join 1.0, re-rank weights W = round 2's choice; the
two checkpoints differ only by the 600 Stage-3 (listener reward) steps. Same SoundFont for every clip.

Chorus: from POP909's annotated MELODY track. An 8-bar window counts as repeated when another window >= 8 bars away
has the same melody (mean per-bar Jaccard of (position, pitch) >= .6); the chorus is the repeated window with the
highest mean melody pitch, moved back up to 4 bars to the nearest phrase start (longest melody rest before the bar),
then to its first occurrence. --start overrides it per song (sid:bar).
    python report/talk/build_talk_clips.py --out talk_demo     (server; writes <out>/audio/*.mp3 and <out>/clips.json)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
import numpy as np  # noqa: E402
import pretty_midi  # noqa: E402
import torch  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.arrange import arrange_songs, listener_terms, segments_of, stitch  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.rewards.voicing import doubling_density  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

SONGS = [330, 210, 220, 520, 640, 170]  # 小幸運, 勇氣, 十年, 曹操, 甜蜜蜜, 光年之外 (all test split: never trained on)
W = {"top": 3, "sync": 3, "npq": 1.2}  # round 2's re-rank weights (key_round2.json "chosen")
SYSTEMS = [("lis3", "llc_lis3"), ("llc", "tmeldq5_llc")]
CONDS = {"strict": {"span": "60", "barre": "no", "maxfret": "5"}, "fret5": {"maxfret": "5"},
         "beg": {"diff": "beg"}, "adv": {"diff": "adv"}}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="talk_demo")
ap.add_argument("--bars", type=int, default=8, help="bars played (fewer if 8 bars exceed --max_sec)")
ap.add_argument("--max_sec", type=float, default=27.0)
ap.add_argument("--start", nargs="*", default=[], help="sid:bar overrides of the chorus start")
ap.add_argument("--conds", action="store_true", help="only the condition variants of llc_lis3 (CONDS) -> clips_cond.json")
ap.add_argument("--mem_fraction", type=float, default=0.2)
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
work = os.path.join(args.out, "work")
os.makedirs(work, exist_ok=True)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
override = {int(a): int(b) for a, b in (x.split(":") for x in args.start)}
by_sid = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}


def bar_sigs(ps):
    sig = [set() for _ in ps.bars]
    starts = np.array([b.start for b in ps.bars])
    for m in ps.melody_track:
        i = int(np.searchsorted(starts, m.onset + 1e-6) - 1)
        if 0 <= i < len(sig):
            sig[i].add((round((m.onset - starts[i]) * 4), m.pitch))
    return sig


def find_chorus(ps, L=8):
    sig = bar_sigs(ps)
    n = len(sig)
    jac = lambda a, b: len(a & b) / len(a | b) if (a or b) else 0.0  # noqa: E731
    sim = lambda i, j: float(np.mean([jac(sig[i + k], sig[j + k]) for k in range(L)]))  # noqa: E731
    pitch = {}
    for m in ps.melody_track:
        i = int(np.searchsorted([b.start for b in ps.bars], m.onset + 1e-6) - 1)
        pitch.setdefault(i, []).append(m.pitch)
    cands = []
    for b in range(n - L + 1):
        if sum(bool(sig[b + k]) for k in range(L)) < L - 1:
            continue
        reps = [c for c in range(n - L + 1) if abs(c - b) >= L and sim(b, c) >= 0.6]
        if reps:
            ps_ = [p for k in range(L) for p in pitch.get(b + k, [])]
            cands.append((float(np.mean(ps_)), b, reps))
    if not cands:
        return None
    _, best, _ = max(cands)

    def rest_before(s):  # quarters of melody silence before the first melody note at/after bar s
        t = ps.bars[s].start
        prev = [m.onset + m.dur for m in ps.melody_track if m.onset < t - 1e-6]
        nxt = [m.onset for m in ps.melody_track if m.onset >= t - 1e-6]
        return (min(nxt) if nxt else t) - (max(prev) if prev else 0.0)

    start = max(range(max(0, best - 4), best + 1), key=lambda s: (rest_before(s), s))
    first = [c for c in range(n - L + 1) if c < start and abs(c - start) >= L and sim(start, c) >= 0.6]
    return min(first) if first else start


def features(segs, tabs):
    lt = [listener_terms(s, t) for s, t in zip(segs, tabs)]
    n = sum(len(t.notes) if t is not None else 0 for t in tabs)
    f1, dbl = [], []
    for s, t in zip(segs, tabs):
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
    return {"notes": n, "top_f1": round(float(np.mean(f1)), 3), "sync": round(float(np.mean([x["sync"] for x in lt])), 3),
            "dbl": round(float(np.mean(dbl)), 3) if dbl else 0.0}


def piano_midi(mid_path, t0, t1, out_mid, tempo):
    pm = pretty_midi.PrettyMIDI(mid_path)
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    for i in pm.instruments:
        if i.is_drum or i.name.upper() not in {"MELODY", "BRIDGE", "PIANO"}:
            continue
        for n in i.notes:
            if t0 - 1e-3 <= n.start < t1:
                inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start - t0, min(n.end, t1 + 1.0) - t0))
    out.instruments.append(inst)
    out.write(out_mid)


tok = Tokenizer()
plan = {}
for sid in SONGS:
    mid, csv = by_sid[sid]
    ps = parse_pop909(mid, csv)
    spq = 60.0 / ps.tempo
    c = override.get(sid, find_chorus(ps))
    nb = args.bars
    while nb > 4 and sum(b.length for b in ps.bars[c:c + nb]) * spq > args.max_sec:
        nb -= 2
    segs = segments_of(ps)
    k0, k1 = max(0, c // 4 - 1), min(len(segs), (c + nb - 1) // 4 + 1)  # one segment of lead-in as context
    chunk = segs[k0:k1]
    base = chunk[0]["start"]
    for s in chunk:
        s["start"] -= base
    played = [s for s in chunk if s["i0"] + len(s["bars"]) > c and s["i0"] < c + nb]
    t0 = (ps.bars[c].start - base) * spq
    t1 = (ps.bars[c + nb - 1].start + ps.bars[c + nb - 1].length - base) * spq
    plan[sid] = dict(ps=ps, spq=spq, chorus_bar=c, bars=nb, chunk=chunk, played=played, t0=t0, t1=t1, base=base, mid=mid)
    print(f"{sid}: chorus bar {c}, {nb} bars, song time {(ps.bars[c].start) * spq:.1f}-"
          f"{(ps.bars[c].start + sum(b.length for b in ps.bars[c:c + nb])) * spq:.1f} s, tempo {ps.tempo:.0f}", flush=True)

def hand_stats(tabs):
    """What a listener / player would notice: notes, notes sounding together, register, frets, hand span, D."""
    from p2g.rewards import fingering as F
    notes = [n for t in tabs if t is not None for n in t.notes]
    capo = next((t.capo for t in tabs if t is not None), 0)
    groups = {}
    for t in tabs:
        if t is None:
            continue
        for n in t.notes:
            groups.setdefault((id(t), n.onset), []).append(n)
    spans, barres, D = [], 0, []
    for t in tabs:
        if t is None or not t.notes:
            continue
        fr = F.viterbi(t)
        spans += list(fr.spans)
        barres += int(sum(bool(b) for b in fr.barres))
        D.append(F.difficulty(fr))
    return {"notes": len(notes), "poly": round(len(notes) / max(1, len(groups)), 2),
            "max_poly": max((len(g) for g in groups.values()), default=0),
            "chord3": round(float(np.mean([len(g) >= 3 for g in groups.values()])), 3) if groups else 0.0,
            "top_pitch": max((n.pitch for n in notes), default=0), "mean_pitch": round(float(np.mean([n.pitch for n in notes])), 1),
            "max_fret": max((n.fret + capo for n in notes), default=0), "max_span_mm": round(float(max(spans, default=0)), 1),
            "barre_onsets": barres, "D": round(float(np.mean(D)), 3) if D else 0.0}


if args.conds:
    model = e2e.get_model("runs/llc_lis3/best.pt")
    out = {"conds": CONDS, "songs": []}
    for sid, p in plan.items():
        entry = {"sid": sid, "variants": {}}
        played = {s["i0"] for s in p["played"]}
        idx = [i for i, s in enumerate(p["chunk"]) if s["i0"] in played]
        for name, cond in [("none", {})] + list(CONDS.items()):
            segs = [dict(x) for x in p["chunk"]]
            pk = arrange_songs(model, tok, [segs], cond, G=8, fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=2,
                               lis=W)[0]
            entry["variants"][name] = hand_stats([pk[i]["tab"] for i in idx])
            if True:  # rendered too for "none", so the page's numbers belong to the clip it plays
                tab, _ = stitch(segs, pk, segs[0]["tempo"])
                m, w = os.path.join(work, f"{sid:03d}_c_{name}.mid"), os.path.join(work, f"{sid:03d}_c_{name}.wav")
                e2e.write_tab_midi(tab, m, lambda q, s=p["spq"]: q * s)
                e2e.render(m, w)
                e2e.to_mp3(w, os.path.join(args.out, "audio", f"{sid:03d}_{name}.mp3"), p["t0"], p["t1"] - p["t0"])
            print(sid, name, entry["variants"][name], flush=True)
        out["songs"].append(entry)
    json.dump(out, open(os.path.join(args.out, "clips_cond.json"), "w"), indent=1)
    print("### TALK COND DONE", flush=True)
    sys.exit(0)

meta = {"W": W, "protocol": "round-2 listening test", "songs": []}
for sid, p in plan.items():
    tag = f"{sid:03d}"
    pm_, pw = os.path.join(work, tag + "_piano.mid"), os.path.join(work, tag + "_piano.wav")
    piano_midi(p["mid"], p["base"] * p["spq"], p["base"] * p["spq"] + p["t1"] + 1.0, pm_, p["ps"].tempo)
    e2e.render(pm_, pw)
    e2e.to_mp3(pw, os.path.join(args.out, "audio", f"{tag}_piano.mp3"), p["t0"], p["t1"] - p["t0"])
    p["song_t0"] = p["ps"].bars[p["chorus_bar"]].start * p["spq"]
    meta["songs"].append({"sid": sid, "chorus_bar": p["chorus_bar"], "bars": p["bars"], "tempo": round(p["ps"].tempo, 1),
                          "song_start_sec": round(p["song_t0"], 1), "clip_sec": round(p["t1"] - p["t0"], 1),
                          "systems": {}})
for name, ck in SYSTEMS:
    model = e2e.get_model(f"runs/{ck}/best.pt")
    for entry in meta["songs"]:
        p = plan[entry["sid"]]
        segs = [dict(x) for x in p["chunk"]]
        pk = arrange_songs(model, tok, [segs], {}, G=8, fix_capo=True, ctx=True, join_w=1.0, oct_w=1.0, beam=2, lis=W)[0]
        tab, _ = stitch(segs, pk, segs[0]["tempo"])
        m, w = os.path.join(work, f"{entry['sid']:03d}_{name}.mid"), os.path.join(work, f"{entry['sid']:03d}_{name}.wav")
        e2e.write_tab_midi(tab, m, lambda q, s=p["spq"]: q * s)
        e2e.render(m, w)
        e2e.to_mp3(w, os.path.join(args.out, "audio", f"{entry['sid']:03d}_{name}.mp3"), p["t0"], p["t1"] - p["t0"])
        played = {s["i0"] for s in p["played"]}
        idx = [i for i, s in enumerate(p["chunk"]) if s["i0"] in played]
        entry["systems"][name] = features([p["chunk"][i] for i in idx], [pk[i]["tab"] for i in idx])
        print(entry["sid"], name, entry["systems"][name], flush=True)
    e2e._MODEL.clear()
json.dump(meta, open(os.path.join(args.out, "clips.json"), "w"), indent=1, ensure_ascii=False)
print("### TALK CLIPS DONE", flush=True)
