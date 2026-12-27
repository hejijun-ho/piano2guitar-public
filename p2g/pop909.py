"""POP909-CL processed MIDI -> PianoScore (piano = MELODY + BRIDGE + PIANO; CHORDS/CSV kept as ground truth for E1)."""
from __future__ import annotations

import csv

import pretty_midi

from .score import Bar, PianoScore, PNote, snap

PC = {"C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5, "F": 5,
      "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
QUAL_MAP = {"M": "maj", "m": "min", "o": "dim", "+": "aug", "D7": "dom7", "M7": "maj7", "m7": "min7",
            "o7": "dim7", "/o7": "hdim7", "sus2": "sus2", "sus4": "sus4", "mM7": "min", "+7": "aug"}


def parse_pop909(midi_path: str, chord_csv: str | None = None) -> PianoScore:
    pm = pretty_midi.PrettyMIDI(midi_path)
    res = pm.resolution
    q = lambda t: pm.time_to_tick(t) / res  # noqa: E731

    notes, melody = [], []
    pop_tracks = {"MELODY", "BRIDGE", "PIANO"}
    generic = not any(i.name.upper() in pop_tracks for i in pm.instruments)  # any piano MIDI: all pitched tracks
    for inst in pm.instruments:
        name = inst.name.upper()
        if inst.is_drum or (not generic and name not in pop_tracks):
            continue
        for n in inst.notes:
            on = snap(q(n.start))
            pn = PNote(on, max(snap(q(n.end)) - on, 1 / 12), n.pitch)
            notes.append(pn)
            if name == "MELODY":
                melody.append(pn)
    notes.sort(key=lambda n: (n.onset, n.pitch))
    melody.sort(key=lambda n: n.onset)
    end = max(n.onset + n.dur for n in notes)

    ts = sorted(((snap(q(t.time)), t.numerator, t.denominator) for t in pm.time_signature_changes), key=lambda x: x[0])
    if not ts or ts[0][0] > 0:
        ts.insert(0, (0.0, 4, 4))
    bars, i, pos = [], 0, 0.0
    while pos < end - 1e-6:
        while i + 1 < len(ts) and ts[i + 1][0] <= pos + 1e-6:
            i += 1
        _, num, den = ts[i]
        length = num * 4.0 / den
        bars.append(Bar(pos, length, num, den))
        pos += length

    tempos = pm.get_tempo_changes()[1]
    tempo = float(tempos[0]) if len(tempos) else 100.0
    # MIDI tempo is per quarter in pretty_midi (scaled PPQ keeps ticks/ppq = quarters)

    chords = []
    if chord_csv:
        with open(chord_csv) as f:
            for row in csv.DictReader(f):
                if row["root"] == "N" or row["quality"] == "N":
                    chords.append((float(row["offset_qb"]), None, "N"))
                else:
                    chords.append((float(row["offset_qb"]), PC[row["root"]], QUAL_MAP.get(row["quality"], "maj")))
    return PianoScore(notes, bars, tempo, chords, melody, meta={"path": midi_path})
