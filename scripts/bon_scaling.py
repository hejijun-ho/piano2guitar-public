"""Best-of-N scaling: does optimising the rule reward keep improving what it is meant to measure?

K samples per POP909 test segment (no condition). For N in 1..K we pick the sample with the highest proxy reward
(the GRPO total without the batch style term) and report, in expectation over random N-subsets:
  proxy           the reward of the pick                      (what is optimised)
  gold metrics    MA / CA vs the HUMAN melody and chords of POP909, melody precision, density   (not optimised)
  coverage@N      the best gold value among the N samples     (what the model can produce at all; pass@k analogue)
KL of best-of-N to the sampling policy is log N - (N-1)/N (Gao et al. 2023), so curves can be read against KL.
Comparing Stage 1 with the RL model tells whether RL added behaviour or only re-weighted what Stage 1 samples.
"""
import argparse
import json
import random
import sys
from bisect import bisect_right

import numpy as np

sys.path.insert(0, ".")
from p2g.content import Content, chord_index, extract  # noqa: E402
from p2g.data import window_notes  # noqa: E402
from p2g.evaluate import chord_accuracy, sample_meta, score_one  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.rewards.melody import melody_f1_strict  # noqa: E402
from p2g.runner import load_model, load_split, pool, run  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402


def gt_label(chords, t):
    i = bisect_right([c[0] for c in chords], t + 1e-6) - 1
    return 0 if i < 0 or chords[i][1] is None else chord_index(chords[i][1], chords[i][2])


def human_content(x, songs):
    ps = songs[x["id"]]
    mel = window_notes(ps.melody_track, ps.bars, x["i0"], x["i0"] + 4)
    mel = sorted({m.onset: m for m in sorted(mel, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)
    E = x["content"]
    return Content(mel, E.beats, [gt_label(x["gt_chords"], s) for s, _ in E.beats], E.bars, E.bass)


TOK = None


def _score(a):
    global TOK
    if TOK is None:
        TOK = Tokenizer()
    x, H, g = a
    r = score_one(TOK, x, g, {})
    if r.get("gate") != 1.0:
        return {"proxy": r["total"], "MA_h": 0.0, "CA_h": 0.0, "mel_P": 0.0, "npb": 0.0, "MA": 0.0, "CA": 0.0}
    _, bars, tuning, tempo = sample_meta(x)
    tab, _ = TOK.decode_tab(g, bars, tuning, tempo)
    oc = extract(tab_pitch_notes(tab), bars)
    return {"proxy": r["total"], "MA": r["MA"], "CA": r["CA"], "mel_P": r["mel_P"],
            "npb": len(tab.notes) / max(len(x["content"].beats), 1),
            "MA_h": melody_f1_strict(H.melody, oc.melody)[0],
            "CA_h": max(chord_accuracy(H, oc, t) for t in range(12))}


ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", required=True, help="name=path,name=path")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--K", type=int, default=32)
ap.add_argument("--out", default="results/bon_scaling.json")
args = ap.parse_args()
tok = Tokenizer()
test = load_split("pop909", "test")
paths = {sid: (mid, csv) for sid, mid, csv in pop909_items("test")}
songs = {sid: parse_pop909(*paths[sid]) for sid in {x["id"] for x in test}}
cand = [x for x in test if len(human_content(x, songs).melody) >= 4]
xs = random.Random(7).sample(cand, min(args.n, len(cand)))
Hs = [human_content(x, songs) for x in xs]
Ns = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= args.K]
gold = ("MA_h", "CA_h", "mel_P", "npb", "MA", "CA")
out = {"n": len(xs), "K": args.K, "kl_bon": {n: round(float(np.log(n) - (n - 1) / n), 3) for n in Ns}}
rng = np.random.default_rng(0)
for spec in args.ckpts.split(","):
    name, path = spec.split("=")
    model, _ = load_model(path)
    _, _, gens = run(model, tok, xs, [{}] * len(xs), mode="full", G=args.K)
    rows = pool().map(_score, [(x, H, g) for i, (x, H) in enumerate(zip(xs, Hs))
                               for g in gens[i * args.K:(i + 1) * args.K]], chunksize=8)
    M = {k: np.array([r[k] for r in rows], np.float32).reshape(len(xs), args.K) for k in ("proxy",) + gold}
    res = {}
    for n in Ns:
        acc = {k: [] for k in ("proxy",) + gold + tuple(f"cov_{g}" for g in ("MA_h", "CA_h"))}
        for _ in range(16):
            idx = np.stack([rng.choice(args.K, n, replace=False) for _ in range(len(xs))])
            pick = idx[np.arange(len(xs)), np.take_along_axis(M["proxy"], idx, 1).argmax(1)]
            for k in ("proxy",) + gold:
                acc[k].append(M[k][np.arange(len(xs)), pick].mean())
            for g in ("MA_h", "CA_h"):
                acc[f"cov_{g}"].append(np.take_along_axis(M[g], idx, 1).max(1).mean())
        res[n] = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
        print(name, n, res[n], flush=True)
    out[name] = res
    del model
json.dump(out, open(args.out, "w"), indent=1)
