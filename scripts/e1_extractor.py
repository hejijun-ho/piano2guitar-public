"""E1: Content Extractor accuracy on POP909-CL (chords vs expert labels; skyline vs MELODY track).
Grid-searches EParams on dev, reports on test, writes configs/eparams.json."""
import itertools
import json
import sys
from bisect import bisect_right

import numpy as np

sys.path.insert(0, ".")
from p2g.content import EParams, chord_index, chord_of, extract  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

MAJ_FAMILY = {"maj": "maj", "dom7": "maj", "maj7": "maj", "aug": "maj", "sus2": "maj", "sus4": "maj",
              "min": "min", "min7": "min", "dim": "min", "dim7": "min", "hdim7": "min"}


def gt_at(chords, t):
    i = bisect_right([c[0] for c in chords], t + 1e-6) - 1
    return chords[i] if i >= 0 else (0, None, "N")


def evaluate(scores, p):
    acc = np.zeros(4)
    n = 0
    for ps in scores:
        c = extract(ps.notes, ps.bars, p)
        for (s, _), lab in zip(c.beats, c.chords):
            _, r, q = gt_at(ps.chords, s)
            if r is None:
                continue
            pr, pq = chord_of(lab)
            n += 1
            acc[0] += pr == r
            acc[1] += pr == r and MAJ_FAMILY.get(pq) == MAJ_FAMILY.get(q)
            acc[2] += lab == chord_index(r, q)
    return acc[:3] / max(n, 1), n


def melody_f1(scores, p):
    tp = fp = fn = 0
    for ps in scores:
        c = extract(ps.notes, ps.bars, p)
        a = {(m.onset, m.pitch) for m in c.melody}
        b = {(m.onset, m.pitch) for m in ps.melody_track}
        tp += len(a & b); fp += len(a - b); fn += len(b - a)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9), pr, rc


def load(split, limit=None):
    out = []
    for k, (sid, mid, csv) in enumerate(pop909_items(split)):
        if limit and k >= limit:
            break
        if csv:
            out.append(parse_pop909(mid, csv))
    return out


if __name__ == "__main__":
    dev, test = load("dev"), load("test")
    print("dev", len(dev), "test", len(test))
    base = EParams()
    print("default dev", evaluate(dev, base))
    best, best_p = -1, base
    grid = dict(alpha=[0.3, 0.6, 1.0], mu=[0.1, 0.25, 0.5], gamma=[0.0, 0.15, 0.3], tau=[0.05, 0.12, 0.25],
                melody_w=[0.25, 0.5, 1.0])
    keys = list(grid)
    sub = dev[:30]
    for vals in itertools.product(*grid.values()):
        p = EParams(**dict(zip(keys, vals)))
        (root, majmin, full), _ = evaluate(sub, p)
        score = majmin + 0.5 * full
        if score > best:
            best, best_p = score, p
            print("new best", dict(zip(keys, vals)), round(root, 4), round(majmin, 4), round(full, 4), flush=True)
    dv, _ = evaluate(dev, best_p)
    ts, n = evaluate(test, best_p)
    mf = melody_f1(test, best_p)
    res = {"params": best_p.__dict__, "dev": dict(zip(["root", "majmin", "full"], dv.tolist())),
           "test": dict(zip(["root", "majmin", "full"], ts.tolist())), "test_beats": n,
           "test_melody_skyline_vs_MELODY_track": dict(zip(["f1", "precision", "recall"], mf))}
    print(json.dumps(res, indent=1))
    json.dump(best_p.__dict__, open("configs/eparams.json", "w"), indent=1)
    json.dump(res, open("results/e1_extractor.json", "w"), indent=1)
