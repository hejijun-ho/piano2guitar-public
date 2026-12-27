"""Arrange a whole piano MIDI file for solo guitar.

    python scripts/arrange.py --midi song.mid --out out/song            # -> out/song.musicxml, .mid, .json
    python scripts/arrange.py --midi song.mid --out out/song --diff beg --maxfret 7 --span 70 --barre no

Input: a POP909-style MIDI (MELODY/BRIDGE/PIANO tracks) or any piano MIDI (all pitched tracks are used).
Timing (--timing auto): a MIDI played without a click (unsteady / free tempo) is re-timed with PM2S beat tracking;
a steady or quantised MIDI keeps its own tempo (p2g/frontend.py, results/front_select_test.json).
The piece is cut into 4-bar segments; each is arranged with G samples conditioned on the last bar of the previous
segment's tab, and the best one (rule-based reward + hand-continuity and melody-octave terms at the seam) is kept
(defaults = best seam setting in results/join_eval_ctxoct.json, "ctx_join_oct"). Open the .musicxml in MuseScore / Guitar Pro; render the .mid to audio
with scripts/render_audio.py."""
import argparse
import json
import os
import sys

sys.path.insert(0, ".")
from p2g.arrange import arrange_songs, segments_of, song_report, stitch, write_midi  # noqa: E402
from p2g.content import extract  # noqa: E402
from p2g.musicxml_tab import tab_to_musicxml  # noqa: E402
from p2g.runner import load_model, pool  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--midi", required=True)
ap.add_argument("--out", required=True, help="output path prefix")
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt",
                help="default: tmeldq5_llc (melody-thinning Stage 1 + GRPO on learned-melody / learned-chord prompts)")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt",
                help="learned melody extractor ('none' = rule skyline melody)")
ap.add_argument("--melody_thr", type=float, default=0.08,
                help="extractor threshold; .08 (not the F1-tuned .30) - missing melody notes hurt more than extra ones")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt",
                help="learned chord recogniser for the prompt chords (README 16; 12-13: CA vs human .761 -> .818 at "
                     "inference, retraining GRPO on these chords adds nothing). 'none' = rule chords")
ap.add_argument("--diff", choices=["beg", "int", "adv"], default=None)
ap.add_argument("--span", choices=["60", "70", "80", "90", "100", "120"], default=None)
ap.add_argument("--barre", choices=["yes", "no"], default=None)
ap.add_argument("--maxfret", choices=["5", "7", "9", "12", "15", "19"], default=None)
ap.add_argument("--G", type=int, default=8, help="candidates per segment (per beam hypothesis)")
ap.add_argument("--beam", type=int, default=2,
                help="beam over whole-song paths (12-13, results/join_eval_beam2_mlp8k8.json: beam 2 x G8 has the best "
                     "overall reward .915 and 20%% fewer melody octave jumps at seams than greedy G8; 4x the generation "
                     "of the old default). --beam 1 --G 4 = fast")
ap.add_argument("--ctx", type=int, default=1, help="1 = previous bar of tab as context (0 = segments independent)")
ap.add_argument("--join", type=float, default=1.0, help="weight of the hand-continuity term at segment joins")
ap.add_argument("--oct", type=float, default=1.0, help="penalty for a melody octave leap at segment joins")
ap.add_argument("--lock", action="store_true", help="melody lock: every melody onset must be played")
ap.add_argument("--title", default=None)
ap.add_argument("--timing", choices=["auto", "nominal", "pm2s"], default="auto",
                help="timing front end (p2g/frontend.py): auto = trust the file's tempo if >= 65.7%% of onsets sit on "
                     "its 16th grid, else re-track the beats with PM2S (for unsteady / free-tempo playing)")
args = ap.parse_args()

cond = {k: getattr(args, k) for k in ("diff", "span", "barre", "maxfret") if getattr(args, k)}
tok = Tokenizer()
import torch  # noqa: E402
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
pool()  # fork the scoring pool before the model touches CUDA / MPS
model, _ = load_model(args.ckpt, device=DEV)
from p2g.frontend import midi_score  # noqa: E402
ps, finfo = midi_score(args.midi, args.timing)
print(f"[arrange] timing front end: {finfo}", file=sys.stderr)
segs = segments_of(ps)
if args.melody_ckpt != "none" and os.path.exists(args.melody_ckpt):
    from p2g.melody_model import MelodyExtractor
    mx = MelodyExtractor(args.melody_ckpt, device=DEV)
    mx.thr = args.melody_thr
    mel = mx([(s["notes"], s["bars"]) for s in segs])
    for s, m in zip(segs, mel):
        s["content"] = extract(s["notes"], s["bars"], melody=m)
if args.chord_ckpt != "none" and os.path.exists(args.chord_ckpt):
    from p2g.chord_model import ChordExtractor
    from p2g.content import Content, beat_grid
    ch = dict(zip([round(b[0], 4) for b in beat_grid(ps.bars)], ChordExtractor(args.chord_ckpt, device=DEV)(ps.notes, ps.bars)))
    for s in segs:
        c = s["content"]
        lc = [ch.get(round(b0 + s["start"], 4), c0) for (b0, _), c0 in zip(c.beats, c.chords)]
        s["content"] = Content(c.melody, c.beats, lc, c.bars, c.bass)
elif args.chord_ckpt != "none":
    print(f"[arrange] {args.chord_ckpt} not found: rule chords (download p2g_chord.pt, see README)", file=sys.stderr)
picks = arrange_songs(model, tok, [segs], cond, G=args.G, fix_capo=True, ctx=bool(args.ctx), join_w=args.join,
                      oct_w=args.oct, lock=args.lock, beam=args.beam)[0]
tab, _ = stitch(segs, picks, ps.tempo)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
title = args.title or os.path.splitext(os.path.basename(args.midi))[0]
open(args.out + ".musicxml", "w").write(tab_to_musicxml(tab, title))
write_midi(tab, args.out + ".mid")
rep = song_report(segs, picks, ps.tempo)
rep.update({"timing": finfo, "cond": cond, "segments": len(segs), "capo": tab.capo, "notes": len(tab.notes)})
json.dump(rep, open(args.out + ".json", "w"), indent=1)
print(json.dumps(rep, indent=1))
