"""Why does a non-skyline melody (human / learned) as input lower CA? Compare input melodies (E skyline, learned L,
human H) and the final model's outputs on the same POP909 test segments: melody density/register, share of tab
onsets that carry a melody note, notes and chord tones per beat, accompaniment above the melody."""
import json
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from p2g.content import Content, chord_of, extract  # noqa: E402
from p2g.data import window_notes  # noqa: E402
from p2g.evaluate import sample_meta  # noqa: E402
from p2g.melody_model import MelodyExtractor  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.runner import load_model, load_split, run  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402

ckpt = sys.argv[1] if len(sys.argv) > 1 else "runs/fin_simple_nokl/best.pt"
tok = Tokenizer()
model, _ = load_model(ckpt)
test = load_split("pop909", "test")
paths = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
songs = {sid: parse_pop909(*paths[sid]) for sid in {x["id"] for x in test}}


def hmel(x):
    ps = songs[x["id"]]
    mel = window_notes(ps.melody_track, ps.bars, x["i0"], x["i0"] + 4)
    return sorted({m.onset: m for m in sorted(mel, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)


cand = [x for x in test if len(hmel(x)) >= 4]
xs = random.Random(7).sample(cand, 200)
lm = MelodyExtractor("runs/melody_ext/best.pt")([(x["notes"], x["bars"]) for x in xs])
out = {}
for name in ("E", "L", "H"):
    samples, ins = [], []
    for x, l in zip(xs, lm):
        E = x["content"]
        m = {"E": E.melody, "L": l, "H": hmel(x)}[name]
        c = Content(m, E.beats, E.chords, E.bars, E.bass)
        samples.append(dict(x, content=c))
        nb = len(E.beats)
        ons = {n.onset for n in x["notes"]}
        above = np.mean([any(n.onset < mm.onset + 1e-6 < n.onset + n.dur and n.pitch > mm.pitch for n in x["notes"])
                         or any(n.onset == mm.onset and n.pitch > mm.pitch for n in x["notes"]) for mm in m]) if m else 0
        ins.append((len(m) / nb, np.mean([mm.pitch for mm in m]) if m else 0, len({mm.onset for mm in m}) / len(ons),
                    above))
    _, _, gens = run(model, tok, samples, [{}] * len(samples), mode="full", G=2)
    o = []
    for i, x in enumerate(samples):
        _, bars, tuning, tempo = sample_meta(x)
        for g in gens[2 * i:2 * i + 2]:
            tab, _ = tok.decode_tab(g, bars, tuning, tempo)
            if tab is None or not tab.notes:
                continue
            nb = len(x["content"].beats)
            ons = sorted({n.onset for n in tab.notes})
            mel_on = {mm.onset for mm in x["content"].melody}
            top = {}
            for n in tab.notes:
                top[n.onset] = max(top.get(n.onset, 0), n.pitch)
            mp = {mm.onset: mm.pitch for mm in x["content"].melody}
            # chord tones per beat (pitch classes of the labelled chord present in the beat)
            ct = []
            for (s, e), ch in zip(x["content"].beats, x["content"].chords):
                r, q = chord_of(ch)
                pcs = {n.pitch % 12 for n in tab.notes if s - 1e-6 <= n.onset < e - 1e-6}
                ct.append(len(pcs))
            o.append((len(tab.notes) / nb, len(ons) / nb, np.mean([o_ in mel_on for o_ in ons]),
                      np.mean([n.pitch for n in tab.notes]), np.mean(ct),
                      np.mean([abs(top[t] - mp[t]) % 12 == 0 for t in mp if t in top]) if mp else 0))
    I, O = np.array(ins), np.array(o)
    out[name] = {"in_mel_per_beat": I[:, 0].mean(), "in_mel_pitch": I[:, 1].mean(), "in_onset_cover": I[:, 2].mean(),
                 "in_piano_above_mel": I[:, 3].mean(),
                 "out_notes_per_beat": O[:, 0].mean(), "out_onsets_per_beat": O[:, 1].mean(),
                 "out_onsets_on_melody": O[:, 2].mean(), "out_mean_pitch": O[:, 3].mean(),
                 "out_pcs_per_beat": O[:, 4].mean(), "out_top_is_melody_pc": O[:, 5].mean()}
    out[name] = {k: round(float(v), 3) for k, v in out[name].items()}
    print(name, out[name], flush=True)
json.dump(out, open("results/diag_melody_input.json", "w"), indent=1)
