"""Real transcription-noise data: render POP909 songs (piano GM 0, FluidSynth + MuseScore_General) and transcribe
them with Basic Pitch. Stores the transcribed notes in seconds per song -> data/processed/bp_pop909.pkl
({sid: {"split", "tempo", "notes": [(start, end, pitch, velocity)]}}), resumable. Used to (1) measure melody
extractors on real transcriptions and (2) train them on it (scripts/train_melody.py --bp_data).
Usage: python scripts/build_bp_pop909.py --splits dev,test,train"""
import argparse
import os
import pickle
import sys
import tempfile
import time

import pretty_midi

sys.path.insert(0, ".")
from p2g import e2e  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="dev,test,train")
ap.add_argument("--out", default="data/processed/bp_pop909.pkl")
ap.add_argument("--method", default="basic_pitch", help="transcriber: basic_pitch | kong (12-15; e.g. --out data/processed/kong_pop909.pkl)")
args = ap.parse_args()
db = pickle.load(open(args.out, "rb")) if os.path.exists(args.out) else {}
tmp = tempfile.mkdtemp()
t0 = time.time()
for split in args.splits.split(","):
    for sid, mid, csv in pop909_items(split):
        if sid in db:
            continue
        ps = parse_pop909(mid, csv)
        pm = pretty_midi.PrettyMIDI(mid)
        for inst in pm.instruments:
            inst.program = 0
        src, wav = os.path.join(tmp, "in.mid"), os.path.join(tmp, "in.wav")
        pm.write(src)
        e2e.render(src, wav)
        tr = e2e.transcribe(wav, method=args.method)
        db[sid] = {"split": split, "tempo": ps.tempo,
                   "notes": [(n.start, n.end, n.pitch, n.velocity) for i in tr.instruments for n in i.notes]}
        if len(db) % 10 == 0:
            pickle.dump(db, open(args.out + ".tmp", "wb"))
            os.replace(args.out + ".tmp", args.out)
            print(f"{len(db)} songs, {time.time() - t0:.0f}s", flush=True)
pickle.dump(db, open(args.out, "wb"))
print("done", len(db), flush=True)
