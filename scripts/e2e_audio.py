"""Dirty input, end to end: how much does arranging from piano AUDIO (instead of clean MIDI) cost?

    python scripts/e2e_audio.py --n 12 --bars 32 --out results/e2e_audio.json

For POP909 test songs: render the piano MIDI to audio (MuseScore General), then arrange the song from
  midi          the clean MIDI (what every earlier table used)
  audio_oracle  Basic Pitch transcription of the audio, beats from the known tempo (transcription errors only)
  audio_track   Basic Pitch transcription + librosa beat tracking (transcription + timing / bar-phase errors)
and score every output on the ORIGINAL beat grid against the human melody track and chord labels (onset tolerance
1/8 beat so all three are scored alike), plus the virtual-guitarist checks and the virtual-listener checks
(p2g/e2e.py). Also reports how well the transcription itself recovers the piano notes.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p2g import e2e  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PianoScore  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/mlp8k8/best.pt")
ap.add_argument("--chord_ckpt", default=None)
ap.add_argument("--beam", type=int, default=1)
ap.add_argument("--melody_midi", action="store_true", help="also use --melody_ckpt in the clean-MIDI mode")
ap.add_argument("--melody_thr", type=float, default=None, help="override the extractor's tuned threshold (lower = more notes)")
ap.add_argument("--oct", type=float, default=0.5)
ap.add_argument("--melody_ckpt", default=None, help="learned melody extractor for the audio modes (midi mode keeps "
                                                    "the annotated melody track)")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--bars", type=int, default=32, help="first N bars of each song (0 = whole song)")
ap.add_argument("--G", type=int, default=4)
ap.add_argument("--modes", default="midi,audio_oracle,audio_track")
ap.add_argument("--work", default="out/e2e_audio")
ap.add_argument("--out", default="results/e2e_audio.json")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--save_tab", action="store_true", help="also write <tag>_<mode>.tab.json (string/fret per note) for the LLM playability judge")
ap.add_argument("--cond", default="", help='condition JSON, e.g. {"diff":"beg"} (12-16)')
ap.add_argument("--ref_reduce", default="", help="comma list of p2g/reduce.py levels: also score the output against "
                "the REDUCED piano's rule content (MA_E_<lv> / CA_E_<lv>), 12-25")
ap.add_argument("--reduce", default="none", help="p2g/reduce.py level applied to the piano before extraction (12-25)")
ap.add_argument("--lis", default="", help='listener rerank terms as JSON, e.g. {"top":1,"sync":1,"npq":0.3} (12-16)')
args = ap.parse_args()
os.makedirs(args.work, exist_ok=True)

items = [it for it in pop909_items("test")]
random.Random(args.seed).shuffle(items)
modes = args.modes.split(",")
e2e.get_model(args.ckpt)


def cut(ps: PianoScore, nb: int) -> PianoScore:
    if not nb or nb >= len(ps.bars):
        return ps
    end = ps.bars[nb - 1].start + ps.bars[nb - 1].length
    keep = lambda ns: [n for n in ns if n.onset < end - 1e-6]  # noqa: E731
    return PianoScore(keep(ps.notes), ps.bars[:nb], ps.tempo, [c for c in ps.chords if c[0] < end],
                      keep(ps.melody_track), ps.meta)


def clip_midi(src_mid, dst_mid, seconds):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(src_mid)
    for inst in pm.instruments:
        inst.notes = [n for n in inst.notes if n.start < seconds]
        for n in inst.notes:
            n.end = min(n.end, seconds + 1.0)
        inst.program = 0
    pm.write(dst_mid)


rows = []
done = 0
for sid, mid, csv in items:
    if done >= args.n:
        break
    ref = parse_pop909(mid, csv)
    if len(ref.bars) < max(args.bars, 8) or not ref.melody_track or not ref.chords:
        continue
    ref = cut(ref, args.bars)
    spq = 60.0 / ref.tempo
    seconds = (ref.bars[-1].start + ref.bars[-1].length) * spq
    tag = f"{sid:03d}"
    pmid, pwav = os.path.join(args.work, tag + "_piano.mid"), os.path.join(args.work, tag + "_piano.wav")
    clip_midi(mid, pmid, seconds)
    e2e.render(pmid, pwav, program=0)
    piano_tr = None
    row = {"sid": sid, "tempo": ref.tempo, "bars": len(ref.bars)}
    for mode in modes:
        t = time.time()
        if mode in ("midi", "midi_b1", "midi_b2"):
            ps, info = ref, {"kind": "midi"}
        else:
            ps, info = e2e.load_input(pwav, beats={"audio_oracle": "oracle", "audio_track": "track",
                                                   "audio_refine": "track_refine", "audio_oracle_pad1": "oracle_pad1",
                                                   "audio_refine_trim": "track_refine_trim",
                                                   "audio_oracle_refine": "oracle_refine",
                                                   "audio_refine_smooth": "track_refine_smooth"}.get(
                                                       mode, mode.replace("audio_refine_smooth", "track_refine_smooth")),
                                              chord_ckpt=args.chord_ckpt, tempo=ref.tempo)
            if piano_tr is None:
                piano_tr = e2e.transcribe(pwav)
                # transcription quality vs the clean MIDI notes (pitch, onset within 50 ms)
                from p2g.score import PNote
                refn = [PNote(n.onset * spq, 0, n.pitch) for n in ref.notes]
                trn = [PNote(n.start, 0, n.pitch) for i in piano_tr.instruments for n in i.notes]
                row["transcription_note_F1"] = round(e2e.tol_f1(refn, trn, 0.05, octave_free=False), 3)
                row["transcription_pc_F1"] = round(e2e.tol_f1(refn, trn, 0.05), 3)
            if mode in ("audio_refine", "audio_refine_trim"):
                row.setdefault("refine_info", {})[mode] = info.get("trim_bars")
            if mode == "audio_refine":
                row["refine"] = {k: info.get(k) for k in ("shift_ms", "bar_phase", "phase_scores")}
            if mode in ("audio_track", "audio_refine", "audio_refine_trim"):
                tr_tempo = info["tempo"]
                row["tracked_tempo"] = round(tr_tempo, 1)
        if mode in ("midi_b1", "midi_b2"):  # rule baselines on the same annotated content (listening-test B1 / B2)
            from p2g.arrange import segments_of, stitch
            from p2g.baselines import arrange as rule_arrange
            segs = segments_of(ps)
            tab = stitch(segs, [{"tab": rule_arrange(s, use_shapes=mode == "midi_b2")} for s in segs], ps.tempo)[0]
        else:
          tab, segs, picks, rep = e2e.arrange_score(ps, args.ckpt, reduce=args.reduce, cond=json.loads(args.cond) if args.cond else {}, G=args.G, chord_ckpt=args.chord_ckpt,
                                                melody_ckpt=args.melody_ckpt if (mode != "midi" or args.melody_midi) else None,
                                                beam=args.beam, oct_w=args.oct, melody_thr=args.melody_thr,
                                                lis=json.loads(args.lis) if args.lis else None)
        sec = e2e.seconds_of(ps, info)
        oq = e2e.notes_to_ref_grid(tab.notes, sec, ref)
        sc = dict(e2e.content_scores(ref, oq), **e2e.listener_song(ref, oq))
        for lv in filter(None, args.ref_reduce.split(",")):
            from p2g.reduce import reduce_notes
            from p2g.score import PianoScore
            rr = e2e.content_scores(PianoScore(reduce_notes(ref.notes, lv, ref.bars), ref.bars, ref.tempo, ref.chords,
                                               ref.melody_track, ref.meta), oq)
            sc[f"MA_E_{lv}"], sc[f"CA_E_{lv}"] = rr["MA_E"], rr["CA_E"]
        gw = os.path.join(args.work, f"{tag}_{mode}.wav")
        gm = os.path.join(args.work, f"{tag}_{mode}.mid")
        e2e.write_tab_midi(tab, gm, sec)
        if args.save_tab:
            json.dump({"song": sid, "mode": mode, "cond": args.cond, "lis": args.lis, "tempo": ps.tempo, "capo": tab.capo,
                       "tuning": list(tab.tuning), "bars": [[b.start, b.length, b.num, b.den] for b in tab.bars],
                       "notes": [[n.onset, n.dur, n.string, n.fret, n.pitch] for n in tab.notes]},
                      open(os.path.join(args.work, f"{tag}_{mode}.tab.json"), "w"))
        e2e.render(gm, gw)
        ac = e2e.audio_checks(pwav, gw, piano_pm=piano_tr)
        gc = e2e.guitar_checks(tab)
        row[mode] = dict(sc, **{k: gc[k] for k in ("playable_share", "D", "level_by_D", "notes_per_quarter",
                                                   "p95_stretch_mm", "mean_fret")}, **ac,
                         seconds=round(time.time() - t, 1))
        print(sid, mode, json.dumps(row[mode]), flush=True)
    rows.append(row)
    done += 1
    json.dump({"rows": rows}, open(args.out, "w"), indent=1)

summ = {}
for mode in modes:
    vals = [r[mode] for r in rows if mode in r]
    summ[mode] = {k: round(float(np.mean([v[k] for v in vals if v.get(k) is not None])), 4)
                  for k in ("MA_h", "CA_h", "lis_top", "lis_sync", "lis_npq", "MA_E", "CA_E", "playable_share", "D", "notes_per_quarter", "chroma_cos",
                            "chroma_cos_shifted4s", "tune_heard_F1", "pitch_classes_heard_F1")
                  + tuple(f"{a}_E_{lv}" for lv in filter(None, args.ref_reduce.split(",")) for a in ("MA", "CA"))}
for k in ("transcription_note_F1", "transcription_pc_F1"):
    v = [r[k] for r in rows if k in r]
    if v:
        summ[k] = round(float(np.mean(v)), 4)
json.dump({"args": vars(args), "summary": summ, "rows": rows}, open(args.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
