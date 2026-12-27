"""Why is CA low? Per-beat breakdown of E(output) chords vs source chords for a checkpoint (and B2 drafts):
exact / root-only / quality-family match, output-N rate, and whether the source root/3rd sound in the beat."""
import argparse
import json
import random
import sys
from collections import Counter

sys.path.insert(0, ".")
from p2g.content import chord_of, chord_tones, extract  # noqa: E402
from p2g.evaluate import melody_f1_strict  # noqa: E402
from p2g.runner import load_model, load_split, run, sample_meta  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402

FAM = {"maj": "M", "maj7": "M", "dom7": "M", "aug": "M", "min": "m", "min7": "m", "dim": "d", "dim7": "d",
       "hdim7": "d", "sus2": "s", "sus4": "s"}


def beat_stats(content, out_notes, bars, st, conf):
    out_c = extract(out_notes, bars)
    _, t = melody_f1_strict(content.melody, out_c.melody)
    t = t or 0
    for (s, ln), a, b in zip(content.beats, content.chords, out_c.chords):
        if not a:
            continue
        ra, qa = chord_of(a)
        rb, qb = chord_of(b)
        st["n"] += 1
        pcs = {(n.pitch - t) % 12 for n in out_notes if n.onset < s + ln - 1e-6 and n.onset + n.dur > s + 1e-6}
        tones = chord_tones(a)
        st["has_root"] += ra in pcs
        st["has_3rd"] += any(pc in pcs for pc, r in tones.items() if r == "3rd")
        st["n_pc"] += len(pcs)
        if rb is None:
            st["out_N"] += 1
            conf[(qa, "N")] += 1
            continue
        rb = (rb - t) % 12
        st["root"] += rb == ra
        st["exact"] += rb == ra and qa == qb
        st["fam"] += rb == ra and FAM[qa] == FAM[qb]
        if rb == ra and qa != qb:
            conf[(qa, qb)] += 1


def report(name, st, conf):
    n = max(st["n"], 1)
    r = {k: round(v / n, 3) for k, v in st.items() if k != "n"}
    r["beats"] = st["n"]
    print(name, json.dumps(r))
    print("  top quality confusions (src->out, same root):", conf.most_common(8))


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=128)
args = ap.parse_args()
tok = Tokenizer()
model, _ = load_model(args.ckpt)
rng = random.Random(0)
for split_name, split in (("gaps", load_split("gaps", "val")), ("pop", load_split("pop909", "dev"))):
    xs = rng.sample(split, min(args.n, len(split)))
    rows, _, gens = run(model, tok, xs, [{}] * len(xs), mode="grammar")
    st, conf = Counter(), Counter()
    std, confd = Counter(), Counter()
    for x, g in zip(xs, gens):
        content, bars, tuning, tempo = sample_meta(x)
        tab, err = tok.decode_tab(g, bars, tuning, tempo)
        if tab is not None:
            beat_stats(content, tab_pitch_notes(tab), bars, st, conf)
        if "draft" in x:
            beat_stats(content, tab_pitch_notes(x["draft"]), bars, std, confd)
        if "tab" in x and split_name == "gaps":
            pass
    report(f"{split_name} model", st, conf)
    if std["n"]:
        report(f"{split_name} B2-draft", std, confd)
