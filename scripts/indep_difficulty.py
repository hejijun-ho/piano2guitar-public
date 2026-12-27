"""Is difficulty control real or does it only exploit our own estimator D (which is also the RL reward)?
Generate T2 outputs (beg/int/adv) and score them with difficulty measures from other papers:
  - Song2Guitar (Ariga et al., ISMIR 2017): a_move = mean index-finger (lowest fretted fret) movement between
    onsets, a_string = mean number of fretting fingers (fretted notes) per onset;
  - Fretting-Transformer (Hamberger et al., 2025): mean over consecutive notes of
    fret_stretch (.5|df| up, .75|df| down) + locality .25(p+q) + vertical stretch (.25 if |ds|<=1 else .5);
  - plus note density and our D.
Reports per-level means and the share of segments whose beg<int<adv ordering holds (pairwise, per segment)."""
import argparse
import json
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from p2g.evaluate import sample_meta  # noqa: E402
from p2g.rewards.style import diff_measures as measures  # noqa: E402
from p2g.runner import load_model, load_split, run  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--G", type=int, default=2)
args = ap.parse_args()
tok = Tokenizer()
model, _ = load_model(args.ckpt)
xs = random.Random(1).sample(load_split("pop909", "test"), args.n)
lv = ["beg", "int", "adv"]
per = {}  # level -> list (per segment) of mean measures over G
for L in lv:
    _, _, gens = run(model, tok, xs, [{"diff": L}] * len(xs), mode="full", G=args.G)
    rows = []
    for i, x in enumerate(xs):
        _, bars, tuning, tempo = sample_meta(x)
        ms = []
        for g in gens[i * args.G:(i + 1) * args.G]:
            tab, _ = tok.decode_tab(g, bars, tuning, tempo)
            if tab is not None and tab.notes:
                ms.append(measures(tab))
        rows.append({k: float(np.mean([m[k] for m in ms])) for k in ms[0]} if ms else None)
    per[L] = rows
out = {"name": args.name}
keys = ["D", "a_move", "a_string", "ft_diff", "density"]
for k in keys:
    means = {L: float(np.mean([r[k] for r in per[L] if r])) for L in lv}
    ok = tot = 0
    for i in range(len(xs)):
        r = [per[L][i] for L in lv]
        if any(v is None for v in r):
            continue
        for a in range(3):
            for b in range(a + 1, 3):
                tot += 1
                ok += r[a][k] < r[b][k]
    out[k] = {"means": {L: round(v, 3) for L, v in means.items()}, "pair_order": round(ok / max(tot, 1), 3)}
print(json.dumps(out))
json.dump(out, open(f"results/indep_diff_{args.name}.json", "w"), indent=1)
