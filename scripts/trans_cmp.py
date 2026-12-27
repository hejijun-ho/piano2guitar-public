"""Transcriber comparison on the e2e renders (12-15): note F1 (pitch + onset within 50 ms) and pitch-class F1 of
Basic Pitch vs the piano-specific Kong et al. CRNN, against the clipped reference MIDI of each song.
Usage: python scripts/trans_cmp.py --work out/e2e_audio90 --methods basic_pitch,kong --out results/trans_cmp90.json"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pretty_midi
from p2g import e2e
from p2g.score import PNote

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="out/e2e_audio90")
ap.add_argument("--methods", default="basic_pitch,kong")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
wavs = sorted(glob.glob(os.path.join(args.work, "*_piano.wav")))
if args.n:
    wavs = wavs[:args.n]
rows = []
for w in wavs:
    ref = pretty_midi.PrettyMIDI(w.replace(".wav", ".mid"))
    refn = [PNote(n.start, 0, n.pitch) for i in ref.instruments if not i.is_drum for n in i.notes]
    row = {"tag": os.path.basename(w)[:-10]}
    for m in args.methods.split(","):
        t = time.time()
        pm = e2e.transcribe(w, method=m)
        trn = [PNote(n.start, 0, n.pitch) for i in pm.instruments for n in i.notes]
        row[m] = {"note_F1": round(e2e.tol_f1(refn, trn, 0.05, octave_free=False), 4),
                  "pc_F1": round(e2e.tol_f1(refn, trn, 0.05), 4), "n_ref": len(refn), "n_tr": len(trn),
                  "sec": round(time.time() - t, 1)}
    rows.append(row)
    print(json.dumps(row), flush=True)
summ = {m: {k: float(np.mean([r[m][k] for r in rows])) for k in ("note_F1", "pc_F1")} for m in args.methods.split(",")}
json.dump({"args": vars(args), "summary": summ, "rows": rows}, open(args.out, "w"), indent=1)
print(json.dumps(summ))
