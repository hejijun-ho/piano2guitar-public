"""Demo clips for unsteady (beginner-like) playing: old vs new timing front end (12-24).

For the 6 demo songs (POP909 test split), take the chorus window of build_talk_clips.py with one 4-bar lead-in,
play it "like a beginner" (simulator of scripts/e2e_unsteady.py, level 'beginner': tempo drift sd .06, jitter 40 ms,
hesitations before 15% of bar lines; illustrative, NOT measured on real players), then arrange it with the
objective-metric best system (tmeldq5_llc + learned melody @ .08 + learned chords, beam 2 x G 8, oct 1.0 = the
scripts/arrange.py default) through four front ends:
  midi_old   the beginner's MIDI read on its file tempo (written at the song's true tempo: the old path's best case)
  midi_new   p2g/frontend.py midi_score(auto): detector -> PM2S + fix_beats
  audio_old  rendered piano -> Basic Pitch -> librosa + refine + smooth 8 (old demo setting)
  audio_new  rendered piano -> Basic Pitch -> beat_this + fix_beats (new demo setting)
Guitar clips are rendered at a steady tempo (each front end's own estimate), i.e. what the arrangement sounds like
when played back cleanly. Scores: MA_h / CA_h against the POP909 human melody / chord labels after mapping the output
back to the written grid (same as scripts/e2e_unsteady.py).
    python report/talk/build_unsteady_clips.py --out report/talk/talk_demo   (server, env p2g_beat)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(HERE, "../../scripts"))
import numpy as np  # noqa: E402
import pretty_midi  # noqa: E402
import torch  # noqa: E402

from e2e_unsteady import LEVELS, make_warp, warp_midi  # noqa: E402
from p2g import e2e  # noqa: E402
from p2g.frontend import midi_score  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import Bar, PianoScore, PNote  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "talk_demo"))
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--level", default="beginner")
ap.add_argument("--mem_fraction", type=float, default=0.4)
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
work = os.path.join(args.out, "work_unsteady")
os.makedirs(work, exist_ok=True)
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
CH = os.path.join(args.out, "chorus_unsteady")  # chorus-only cuts (no lead-in) for the listening survey
os.makedirs(CH, exist_ok=True)
clips = json.load(open(os.path.join(args.out, "clips.json"), encoding="utf-8"))
by_sid = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}


def window(ps: PianoScore, a: int, b: int) -> PianoScore:
    s0, end = ps.bars[a].start, ps.bars[b - 1].start + ps.bars[b - 1].length
    sh = lambda ns: [PNote(n.onset - s0, n.dur, n.pitch) for n in ns if s0 - 1e-6 <= n.onset < end - 1e-6]  # noqa: E731
    before = [c for c in ps.chords if c[0] <= s0 + 1e-6]
    ch = ([(0.0,) + tuple(before[-1][1:])] if before else []) + \
         [(c[0] - s0,) + tuple(c[1:]) for c in ps.chords if s0 + 1e-6 < c[0] < end]
    bars = [Bar(x.start - s0, x.length, x.num, x.den) for x in ps.bars[a:b]]
    return PianoScore(sh(ps.notes), bars, ps.tempo, ch, sh(ps.melody_track), ps.meta)


def excerpt_midi(mid, t0, t1, path, tempo):
    pm = pretty_midi.PrettyMIDI(mid)
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    for i in pm.instruments:
        if i.is_drum or i.name.upper() not in {"MELODY", "BRIDGE", "PIANO"}:
            continue
        for n in i.notes:
            if t0 - 1e-3 <= n.start < t1:
                inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start - t0, min(n.end, t1 + 0.5) - t0))
    inst.notes.sort(key=lambda n: (n.start, n.pitch))
    out.instruments.append(inst)
    out.write(path)


def with_tempo(src, dst, tempo):
    pm = pretty_midi.PrettyMIDI(src)
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    out.instruments = pm.instruments
    out.write(dst)


e2e.get_model(args.ckpt)
res = {"level": args.level, "level_params": LEVELS[args.level], "ckpt": args.ckpt, "songs": []}
for s in clips["songs"]:
    sid, c, nb = s["sid"], s["chorus_bar"], s["bars"]
    mid, csv = by_sid[sid]
    full = parse_pop909(mid, csv)
    a = max(0, c - 4)
    ref = window(full, a, c + nb)
    spq = 60.0 / full.tempo
    t0, t1 = full.bars[a].start * spq, (full.bars[c + nb - 1].start + full.bars[c + nb - 1].length) * spq
    tag = f"{sid:03d}"
    steady = os.path.join(work, tag + "_steady.mid")
    excerpt_midi(mid, t0, t1, steady, full.tempo)
    seconds = t1 - t0
    rng = np.random.default_rng(args.seed * 1000 + sid)
    P, W, Winv = make_warp(int(round(seconds / spq)) + 8, spq, LEVELS[args.level], rng)
    beg = os.path.join(work, tag + "_beg.mid")
    warp_midi(steady, beg + ".tmp.mid", seconds + 0.01, W, LEVELS[args.level]["jit"], rng)
    with_tempo(beg + ".tmp.mid", beg, full.tempo)  # file tempo = the song's tempo (old path's best case)
    beg_wav = os.path.join(work, tag + "_beg.wav")
    e2e.render(beg, beg_wav, program=0)
    e2e.to_mp3(e2e.render(steady, os.path.join(work, tag + "_steady.wav"), program=0),
               os.path.join(args.out, "audio", f"{tag}_u_steady.mp3"))
    e2e.to_mp3(beg_wav, os.path.join(args.out, "audio", f"{tag}_u_beg.mp3"))
    lead_s = (ref.bars[c - a].start) * spq  # chorus start in the steady excerpt (seconds)
    e2e.to_mp3(os.path.join(work, tag + "_steady.wav"), os.path.join(CH, f"{tag}_steady.mp3"), lead_s, seconds - lead_s)
    e2e.to_mp3(beg_wav, os.path.join(CH, f"{tag}_beg.mp3"), W(lead_s), W(seconds) - W(lead_s))
    entry = {"sid": sid, "bars": [a, c + nb], "steady_sec": round(seconds, 1), "beg_sec": round(W(seconds), 1)}
    for name in ("midi_old", "midi_new", "audio_old", "audio_new"):
        if name == "midi_old":
            ps, info = midi_score(beg, "nominal")
        elif name == "midi_new":
            ps, info = midi_score(beg, "auto")
        else:
            ps, info = e2e.load_input(beg_wav, beats="track_refine_smooth" if name == "audio_old" else "beatthis_fix")
        ps = PianoScore(ps.notes, ps.bars, ps.tempo, [], [], ps.meta)
        tab, segs, picks, rep = e2e.arrange_score(ps, args.ckpt, {}, G=8, beam=2, oct_w=1.0, chord_ckpt=args.chord_ckpt,
                                                  melody_ckpt=args.melody_ckpt, melody_thr=0.08)
        sec = e2e.seconds_of(ps, {})
        oq = e2e.notes_to_ref_grid(tab.notes, lambda q: Winv(sec(q)), ref)
        sc = dict(e2e.content_scores(ref, oq), **e2e.listener_song(ref, oq))
        m, w = os.path.join(work, f"{tag}_{name}.mid"), os.path.join(work, f"{tag}_{name}.wav")
        e2e.write_tab_midi(tab, m, lambda q, k=60.0 / ps.tempo: q * k)
        e2e.to_mp3(e2e.render(m, w), os.path.join(args.out, "audio", f"{tag}_u_{name}.mp3"))
        # chorus start in this output: performance time of the written chorus start -> this front end's grid index
        bt = (ps.meta or {}).get("beat_times")
        q = float(np.interp(W(lead_s), np.asarray(bt, float), np.arange(len(bt), dtype=float))) if bt else lead_s / spq
        cs = q * 60.0 / ps.tempo
        dur = max((n.onset + n.dur for n in tab.notes), default=0.0) * 60.0 / ps.tempo - cs
        e2e.to_mp3(w, os.path.join(CH, f"{tag}_{name}.mp3"), cs, min(dur + 1.0, 40.0))
        entry[name] = {"MA_h": round(sc["MA_h"], 3), "CA_h": round(sc["CA_h"], 3), "tempo": round(ps.tempo, 1),
                       "frontend": info.get("frontend", info.get("beats")), "nom_fit": info.get("nom_fit")}
        print(sid, name, entry[name], flush=True)
    res["songs"].append(entry)
    json.dump(res, open(os.path.join(args.out, "clips_unsteady.json"), "w"), indent=1, ensure_ascii=False)
print("### UNSTEADY CLIPS DONE", flush=True)
