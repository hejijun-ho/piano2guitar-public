"""Build the listening-test stimuli (run on a machine with the model; the web server only serves the result).

    python listening_test/build_stimuli.py --out listening_test/site/audio --n_mos 5 --n_diff 3 --n_long 2

Round 2 (12-16, the current default pipeline; round 1 on 12-13 used the old mlp8k8 + plain beat tracking): the first
32 bars of each chosen POP909 test song are arranged by every system exactly as scripts/arrange.py / the e2e eval do
(tmeldq5_llc, learned melody ext5bp @ .08, learned chords, beam 2 x G 8, octave-jump weight 1.0). All systems,
including the rule baselines, get the SAME extracted melody and chords (fair input). Clips are cut by time from bars
16-32, so every version of a song covers exactly the same music:
  mos   bars 4-12 of the chunk (8 bars, after one lead-in segment so the seam context is real)
  long  the whole 16-bar chunk (3 segment seams), Ours only
Systems (blind ids in the manifest; the mapping lives in a private file the server never sends):
  ours        default model on the piano MIDI, no condition
  ours_audio  default pipeline on piano AUDIO: rendered piano -> Basic Pitch -> beat tracking + refine + smoothing
              (track_refine_smooth) -> learned melody / chords -> model
  b2          rule baseline: melody + bass + Fretwork chord shapes, optimal fingering
  b1          rule baseline: melody + lowest note only (low anchor)
  beg/int/adv default model with the difficulty condition (difficulty perception part)
  catch       the 'ours' clip of a DIFFERENT song (attention check: should score low on "same song")
All audio: the same soundfont (MuseScore General; piano GM 0, nylon guitar GM 24), loudness-normalised to -20 LUFS.
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pretty_midi  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.arrange import stitch  # noqa: E402
from p2g.baselines import arrange as rule_arrange  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PianoScore  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="listening_test/site/audio")
ap.add_argument("--private", default="listening_test/private")
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--melody_thr", type=float, default=0.08)
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--beam", type=int, default=2)
ap.add_argument("--oct", type=float, default=1.0)
ap.add_argument("--audio_beats", default="track_refine_smooth")
ap.add_argument("--round", type=int, default=2, help="mixed into the clip ids so rounds never share an id")
ap.add_argument("--n_mos", type=int, default=5)
ap.add_argument("--n_diff", type=int, default=3)
ap.add_argument("--n_long", type=int, default=2)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(args.private, exist_ok=True)
work = os.path.join(args.private, "work")
os.makedirs(work, exist_ok=True)

SALT = random.Random(args.seed).getrandbits(64) + (args.round - 1)


def cid(*parts) -> str:
    return hashlib.sha1(("|".join(map(str, parts)) + str(SALT)).encode()).hexdigest()[:12]


# ---- choose songs: 4/4, >= 36 bars, moderate tempo, has a melody track and chord labels
cands = []
for sid, mid, csv in pop909_items("test"):
    ps = parse_pop909(mid, csv)
    if len(ps.bars) >= 36 and all(b.num == 4 and b.den == 4 for b in ps.bars[16:32]) and 60 <= ps.tempo <= 140 \
            and len(ps.melody_track) > 50 and ps.chords:
        cands.append((sid, mid, csv))
rng = random.Random(args.seed)
rng.shuffle(cands)
need = args.n_mos + args.n_diff + args.n_long
songs = cands[:need]
print(f"{len(cands)} eligible test songs, using {len(songs)}", flush=True)

e2e.get_model(args.ckpt)
B0, NBAR = 16, 16


def clip_piano_midi(ps, mid_path, out_mid, nbar):
    """First nbar bars of the source MIDI (all pitched tracks), piano program; returns its length in seconds."""
    pm = pretty_midi.PrettyMIDI(mid_path)
    spq = 60.0 / ps.tempo
    t1 = (ps.bars[nbar - 1].start + ps.bars[nbar - 1].length) * spq
    out = pretty_midi.PrettyMIDI(initial_tempo=ps.tempo)
    inst = pretty_midi.Instrument(program=0, name="Piano")
    names = {i.name.upper() for i in pm.instruments}
    pop = {"MELODY", "BRIDGE", "PIANO"} & names
    for i in pm.instruments:
        if i.is_drum or (pop and i.name.upper() not in pop):
            continue
        for n in i.notes:
            if n.start < t1:
                inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start, min(n.end, t1 + 1.0)))
    out.instruments.append(inst)
    out.write(out_mid)
    return t1


def cut(ps, nb):
    end = ps.bars[nb - 1].start + ps.bars[nb - 1].length
    keep = lambda ns: [n for n in ns if n.onset < end - 1e-6]  # noqa: E731
    return PianoScore(keep(ps.notes), ps.bars[:nb], ps.tempo, [c for c in ps.chords if c[0] < end],
                      keep(ps.melody_track), ps.meta)


def model_arr(ps, cond):
    """Same call as the e2e eval / arrange.py default. Returns (tab, segs with the extracted content)."""
    tab, segs, _, _ = e2e.arrange_score(ps, args.ckpt, cond, G=args.G, chord_ckpt=args.chord_ckpt,
                                        melody_ckpt=args.melody_ckpt, melody_thr=args.melody_thr, beam=args.beam,
                                        oct_w=args.oct)
    return tab, segs


def rule_tab(segs, shapes, tempo):
    return stitch(segs, [{"tab": rule_arrange(s, use_shapes=shapes)} for s in segs], tempo)[0]


def render_tab(tab, sec, name):
    m = os.path.join(work, name + ".mid")
    w = os.path.join(work, name + ".wav")
    e2e.write_tab_midi(tab, m, sec)
    e2e.render(m, w)
    return w


public = {"songs": []}   # served to the browser: ids only
private = {"clips": {}, "songs": []}  # system names, checks; never served
roles = (["mos"] * args.n_mos) + (["diff"] * args.n_diff) + (["long"] * args.n_long)
ours_mos_clip = {}
for (sid, mid, csv), role in zip(songs, roles):
    ps = cut(parse_pop909(mid, csv), B0 + NBAR)
    spq = 60.0 / ps.tempo
    tag = f"{sid:03d}"
    pmid = os.path.join(work, f"{tag}_piano.mid")
    dur = clip_piano_midi(ps, mid, pmid, B0 + NBAR)
    pwav = os.path.join(work, f"{tag}_piano.wav")
    e2e.render(pmid, pwav, program=0)
    sec = lambda q: q * spq  # noqa: E731
    mos_t0, mos_t1 = ps.bars[B0 + 4].start * spq, ps.bars[B0 + 12].start * spq  # bars 4..12 of the 16-bar chunk
    systems = {}
    if role == "mos":
        tab, segs = model_arr(ps, {})
        systems["ours"] = render_tab(tab, sec, f"{tag}_ours")
        systems["b2"] = render_tab(rule_tab(segs, True, ps.tempo), sec, f"{tag}_b2")
        systems["b1"] = render_tab(rule_tab(segs, False, ps.tempo), sec, f"{tag}_b1")
        aps, info = e2e.load_input(pwav, beats=args.audio_beats, chord_ckpt=args.chord_ckpt)
        atab, _ = model_arr(aps, {})
        systems["ours_audio"] = render_tab(atab, e2e.seconds_of(aps, info), f"{tag}_ours_audio")
    elif role == "diff":
        for lv in ("beg", "int", "adv"):
            systems[lv] = render_tab(model_arr(ps, {"diff": lv})[0], sec, f"{tag}_{lv}")
    else:
        systems["ours"] = render_tab(model_arr(ps, {})[0], sec, f"{tag}_ours_long")
    entry = {"song": cid("song", sid), "role": role, "clips": []}
    pentry = {"sid": sid, "role": role, "tempo": ps.tempo, "clips": {}}
    t0, t1 = (mos_t0, mos_t1) if role in ("mos", "diff") else (ps.bars[B0].start * spq, dur)
    ref_id = cid("ref", sid, role)
    e2e.to_mp3(pwav, os.path.join(args.out, ref_id + ".mp3"), t0, t1 - t0)
    entry["reference"] = ref_id
    private["clips"][ref_id] = {"sid": sid, "system": "piano", "role": role}
    for name, wav in systems.items():
        c = cid(name, sid, role)
        e2e.to_mp3(wav, os.path.join(args.out, c + ".mp3"), t0, t1 - t0)
        entry["clips"].append(c)
        private["clips"][c] = {"sid": sid, "system": name, "role": role}
        if name == "ours" and role == "mos":
            ours_mos_clip[sid] = (wav, t0, t1)
    public["songs"].append(entry)
    private["songs"].append(pentry)
    print(f"song {sid} ({role}): {sorted(systems)}", flush=True)

# attention check: one mos song gets the 'ours' clip of another mos song
mos = [e for e in public["songs"] if e["role"] == "mos"]
if len(mos) >= 2:
    tgt, src = mos[0], mos[1]
    src_sid = private["clips"][src["reference"]]["sid"]
    tgt_sid = private["clips"][tgt["reference"]]["sid"]
    wav, t0, t1 = ours_mos_clip[src_sid]
    c = cid("catch", tgt_sid, src_sid)
    e2e.to_mp3(wav, os.path.join(args.out, c + ".mp3"), t0, t1 - t0)
    tgt["clips"].append(c)
    private["clips"][c] = {"sid": tgt_sid, "system": "catch", "role": "mos", "from_sid": src_sid}

json.dump(public, open(os.path.join(os.path.dirname(args.out), "manifest.json"), "w"), indent=1)
json.dump(private, open(os.path.join(args.private, "key.json"), "w"), indent=1)
print("clips:", len(private["clips"]), flush=True)
