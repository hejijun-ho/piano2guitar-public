"""Render MIDI files to WAV with FluidSynth (same synth/soundfont for every system, for fair listening tests).

    python scripts/render_audio.py results/demo/*.mid            # -> .wav next to each .mid
    python scripts/render_audio.py --sf2 my_guitar.sf2 a.mid b.mid

Needs the `fluidsynth` binary (brew install fluid-synth / apt install fluidsynth). Default soundfont: the small
General-MIDI TimGM6mb.sf2 that ships with pretty_midi (guitar = program 24, piano = program 0)."""
import argparse
import os
import shutil
import subprocess
import sys

import pretty_midi

ap = argparse.ArgumentParser()
ap.add_argument("midis", nargs="+")
ap.add_argument("--sf2", default=os.path.join(os.path.dirname(pretty_midi.__file__), "TimGM6mb.sf2"))
ap.add_argument("--rate", type=int, default=44100)
args = ap.parse_args()
if not shutil.which("fluidsynth"):
    sys.exit("fluidsynth not found (brew install fluid-synth / apt install fluidsynth)")
for m in args.midis:
    wav = os.path.splitext(m)[0] + ".wav"
    subprocess.run(["fluidsynth", "-ni", "-g", "0.8", "-r", str(args.rate), "-F", wav, args.sf2, m],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(wav)
