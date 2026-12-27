"""Do real GAPS tabs at lower difficulty levels have fewer notes / thinner chords? (checks whether 'beg as dense as adv'
in our RL outputs is unlike real data). Levels from our D terciles (p2g.data.level_of)."""
import json
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from p2g.data import level_of  # noqa: E402
from p2g.rewards.style import idiom_features  # noqa: E402
from p2g.runner import load_split  # noqa: E402

from p2g.rewards.style import diff_measures as measures  # noqa: E402
from p2g.rewards.total import physics  # noqa: E402


def one(x):
    t = x["tab"]
    if not t.notes:
        return None
    m = measures(t)
    m.update({k: v for k, v in idiom_features(t).items()})
    return m


if __name__ == "__main__":
    ph = physics()
    xs = load_split("gaps", "train")
    with get_context("fork").Pool(28) as p:
        ms = [m for m in p.map(one, xs, chunksize=16) if m]
    out = {}
    for L in ("beg", "int", "adv"):
        sub = [m for m in ms if level_of(m["D"], ph) == L]
        out[L] = {"n": len(sub), **{k: round(float(np.mean([m[k] for m in sub])), 3) for k in ms[0]}}
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/gaps_level_stats.json", "w"), indent=1)
