"""Demo clips for 'simplify the piano first' (12-25, user idea): old vs new on the 6 demo choruses.

Input = the chorus of each demo song (clips.json chorus_bar, bars), clean POP909 MIDI.
  piano_full    the original piano (reference)
  piano_<lv>    the same piano after p2g/reduce.py level <lv> (what the new system 'sees')
  g_old         tmeldq5_llc (objective-best) on the full piano  = current default
  g_<name>      each --variant name=ckpt:level  (e.g. red_beg=runs/red_beg/best.pt:beg)
All guitar versions: learned melody @ .08 + learned chords, beam 2 x G 8, oct 1.0 (scripts/arrange.py default).
Scores: MA_h / CA_h vs the POP909 human labels of the ORIGINAL piano, plus notes per quarter.
    python report/talk/build_reduce_clips.py --variant red_beg=runs/red_beg/best.pt:beg   (server, env p2g_e2e)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../.."))
import pretty_midi  # noqa: E402
import torch  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.reduce import reduce_notes  # noqa: E402
from p2g.score import Bar, PianoScore, PNote  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "talk_demo"))
ap.add_argument("--base_ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--variant", action="append", default=[], help="name=ckpt:level")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--mem_fraction", type=float, default=0.4)
args = ap.parse_args()
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
work = os.path.join(args.out, "work_reduce")
os.makedirs(work, exist_ok=True)
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
clips = json.load(open(os.path.join(args.out, "clips.json"), encoding="utf-8"))
by_sid = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
VARS = [("old", args.base_ckpt, "none")] + [(v.split("=")[0],) + tuple(v.split("=")[1].rsplit(":", 1)) for v in args.variant]


def window(ps: PianoScore, a: int, b: int) -> PianoScore:
    s0, end = ps.bars[a].start, ps.bars[b - 1].start + ps.bars[b - 1].length
    sh = lambda ns: [PNote(n.onset - s0, n.dur, n.pitch) for n in ns if s0 - 1e-6 <= n.onset < end - 1e-6]  # noqa: E731
    before = [c for c in ps.chords if c[0] <= s0 + 1e-6]
    ch = ([(0.0,) + tuple(before[-1][1:])] if before else []) + \
         [(c[0] - s0,) + tuple(c[1:]) for c in ps.chords if s0 + 1e-6 < c[0] < end]
    bars = [Bar(x.start - s0, x.length, x.num, x.den) for x in ps.bars[a:b]]
    return PianoScore(sh(ps.notes), bars, ps.tempo, ch, sh(ps.melody_track), ps.meta)


def piano_midi(notes, spq, path):
    pm = pretty_midi.PrettyMIDI(initial_tempo=60.0 / spq)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    inst.notes = [pretty_midi.Note(80, n.pitch, n.onset * spq, (n.onset + n.dur) * spq) for n in notes]
    pm.instruments.append(inst)
    pm.write(path)
    return path


res = {"variants": VARS, "songs": []}
for s in clips["songs"]:
    sid, c, nb = s["sid"], s["chorus_bar"], s["bars"]
    mid, csv = by_sid[sid]
    full = parse_pop909(mid, csv)
    ref = window(full, c, c + nb)
    spq = 60.0 / full.tempo
    quarters = sum(b.length for b in ref.bars)
    tag = f"{sid:03d}"
    entry = {"sid": sid, "bars": [c, c + nb]}
    levels = sorted({lv for _, _, lv in VARS} | {"none"})
    for lv in levels:
        ns = ref.notes if lv == "none" else reduce_notes(ref.notes, lv, ref.bars)
        key = "piano_full" if lv == "none" else f"piano_{lv}"
        w = e2e.render(piano_midi(ns, spq, os.path.join(work, f"{tag}_{key}.mid")), os.path.join(work, f"{tag}_{key}.wav"), program=0)
        e2e.to_mp3(w, os.path.join(args.out, "audio", f"{tag}_r_{key}.mp3"))
        entry[key] = {"npq": round(len(ns) / quarters, 2)}
    inp = PianoScore(ref.notes, ref.bars, ref.tempo, [], [], ref.meta)
    for name, ckpt, lv in VARS:
        tab, segs, picks, rep = e2e.arrange_score(inp, ckpt, {}, G=8, beam=2, oct_w=1.0, chord_ckpt=args.chord_ckpt,
                                                  melody_ckpt=args.melody_ckpt, melody_thr=0.08, reduce=lv)
        sc = e2e.content_scores(ref, tab.notes)
        m, w = os.path.join(work, f"{tag}_g_{name}.mid"), os.path.join(work, f"{tag}_g_{name}.wav")
        e2e.write_tab_midi(tab, m, lambda q: q * spq)
        e2e.to_mp3(e2e.render(m, w), os.path.join(args.out, "audio", f"{tag}_r_g_{name}.mp3"))
        entry["g_" + name] = {"MA_h": round(sc["MA_h"], 3), "CA_h": round(sc["CA_h"], 3),
                              "npq": round(len(tab.notes) / quarters, 2), "ckpt": ckpt, "reduce": lv}
        print(sid, name, entry["g_" + name], flush=True)
    res["songs"].append(entry)
    json.dump(res, open(os.path.join(args.out, "clips_reduce.json"), "w"), indent=1, ensure_ascii=False)
print("### REDUCE CLIPS DONE", flush=True)
