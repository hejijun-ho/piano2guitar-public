"""Correction survey (12-16): the round-1 listening test (12-13) rendered Ours with the old mlp8k8 model and
Ours-audio with the old audio path (plain beat tracker, no learned melody/chords). Only those two systems are re-made;
everything else of round 1 stays valid. For each round-1 MOS song this builds
  ours2        current default model (tmeldq5_llc, beam 2 x G 8, octave weight 1.0) on the SAME content as round 1's
               Ours / B2 (annotated melody + chord labels of the same 16-bar chunk)
  ours_audio2  current audio path on the same chunk's piano audio: Basic Pitch -> beat tracking + refine + smoothing
               -> learned melody (ext5bp @ .08) / learned chords -> same model
and reuses, byte for byte, round 1's piano reference and B2 clip (anchor: re-rating B2 lets us put both rounds on
one scale). Output: <out>/audio/*.mp3 (new ids), <out>/manifest.json, <private>/key_fix.json.
    python listening_test/build_fix.py --r1_key listening_test/private/key.json --r1_audio <round-1 audio dir>
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pretty_midi  # noqa: E402

from p2g import e2e  # noqa: E402
from p2g.arrange import arrange_songs, segments_of, stitch  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--r1_key", required=True)
ap.add_argument("--r1_audio", required=True)
ap.add_argument("--out", default="ls_fix/site")
ap.add_argument("--private", default="ls_fix/private")
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--melody_thr", type=float, default=0.08)
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--beam", type=int, default=2)
ap.add_argument("--oct", type=float, default=1.0)
ap.add_argument("--audio_beats", default="track_refine_smooth")
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
work = os.path.join(args.private, "work")
os.makedirs(work, exist_ok=True)

r1 = json.load(open(args.r1_key))["clips"]
mos_sids = sorted({c["sid"] for c in r1.values() if c["role"] == "mos" and c["system"] != "catch"})
by_sid = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
tok = Tokenizer()
model = e2e.get_model(args.ckpt)
B0, NBAR = 16, 16


def cid(*parts) -> str:
    return hashlib.sha1(("fix|" + "|".join(map(str, parts))).encode()).hexdigest()[:12]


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
    return t1 - t0


def chunk_segments(ps):  # identical to round 1
    segs = segments_of(ps)
    k0 = B0 // 4
    sub = segs[k0:k0 + NBAR // 4]
    base = sub[0]["start"]
    for s in sub:
        s["start"] = s["start"] - base
    return sub


def render_tab(tab, sec, name):
    m, w = os.path.join(work, name + ".mid"), os.path.join(work, name + ".wav")
    e2e.write_tab_midi(tab, m, sec)
    e2e.render(m, w)
    return w


public, private = {"songs": []}, {"clips": {}, "songs": []}
for sid in mos_sids:
    mid, csv = by_sid[sid]
    ps = parse_pop909(mid, csv)
    spq = 60.0 / ps.tempo
    tag = f"{sid:03d}"
    pmid, pwav = os.path.join(work, f"{tag}_piano.mid"), os.path.join(work, f"{tag}_piano.wav")
    chunk_piano_midi(ps, mid, pmid)
    e2e.render(pmid, pwav, program=0)
    sec = lambda q: q * spq  # noqa: E731
    t0, t1 = 4 * 4 * spq, 12 * 4 * spq  # bars 4..12 of the chunk, as in round 1
    segs = chunk_segments(ps)
    picks = arrange_songs(model, tok, [segs], {}, G=args.G, fix_capo=True, ctx=True, join_w=1.0, oct_w=args.oct,
                          beam=args.beam)[0]
    wavs = {"ours2": render_tab(stitch(segs, picks, segs[0]["tempo"])[0], sec, f"{tag}_ours2")}
    aps, info = e2e.load_input(pwav, beats=args.audio_beats, chord_ckpt=args.chord_ckpt)
    atab = e2e.arrange_score(aps, args.ckpt, {}, G=args.G, chord_ckpt=args.chord_ckpt, melody_ckpt=args.melody_ckpt,
                             melody_thr=args.melody_thr, beam=args.beam, oct_w=args.oct)[0]
    wavs["ours_audio2"] = render_tab(atab, e2e.seconds_of(aps, info), f"{tag}_ours_audio2")
    entry = {"song": cid("song", sid), "role": "mos", "clips": []}
    for name, w in wavs.items():
        c = cid(name, sid)
        e2e.to_mp3(w, os.path.join(args.out, "audio", c + ".mp3"), t0, t1 - t0)
        entry["clips"].append(c)
        private["clips"][c] = {"sid": sid, "system": name, "role": "mos"}
    for old, c in r1.items():  # reuse round 1's piano reference and B2 clip byte for byte
        if c["sid"] == sid and c["role"] == "mos" and c["system"] in ("piano", "b2"):
            shutil.copy(os.path.join(args.r1_audio, old + ".mp3"), os.path.join(args.out, "audio", old + ".mp3"))
            private["clips"][old] = {"sid": sid, "system": c["system"], "role": "mos", "round1_clip": True}
            if c["system"] == "piano":
                entry["reference"] = old
            else:
                entry["clips"].append(old)
    public["songs"].append(entry)
    private["songs"].append({"sid": sid, "role": "mos", "tempo": ps.tempo})
    print(f"song {sid}: {sorted(wavs)} + r1 piano/b2", flush=True)

json.dump(public, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
json.dump(private, open(os.path.join(args.private, "key_fix.json"), "w"), indent=1)
print("clips:", len(private["clips"]), flush=True)
