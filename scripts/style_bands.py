"""GAPS-train [p10, p90] bands of the idiom features -> p2g/rewards/style_bands.json (for R_style)."""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from p2g.rewards.style import idiom_features  # noqa: E402
from p2g.runner import load_split  # noqa: E402

from multiprocessing import get_context  # noqa: E402

from p2g.data import level_of  # noqa: E402
from p2g.rewards import fingering as F  # noqa: E402
from p2g.rewards.total import physics  # noqa: E402


def feat_level(tab):
    return idiom_features(tab), level_of(F.difficulty(F.viterbi(tab)), physics())


with get_context("fork").Pool(28) as pool:
    fl = pool.map(feat_level, [x["tab"] for x in load_split("gaps", "train") if x["tab"].notes], chunksize=16)
rows = [f for f, _ in fl]
out = {"bands": {k: [float(np.percentile([r[k] for r in rows], 10)), float(np.percentile([r[k] for r in rows], 90))]
                 for k in rows[0]}, "hist": {}}
for k in rows[0]:  # reference histograms for the batch distribution-matching reward (12 bins, p0.5..p99.5)
    v = np.array([r[k] for r in rows])
    lo, hi = np.percentile(v, [0.5, 99.5])
    edges = np.linspace(lo, hi + 1e-9, 13)
    p = np.histogram(np.clip(v, lo, hi), edges)[0] + 0.5
    out["hist"][k] = {"edges": edges.tolist(), "p": (p / p.sum()).tolist()}
    for L in ("beg", "int", "adv"):  # same bins, per difficulty level (for --style_level)
        vl = np.array([f[k] for f, lv in fl if lv == L])
        pl = np.histogram(np.clip(vl, lo, hi), edges)[0] + 0.5
        out.setdefault("hist_level", {}).setdefault(L, {})[k] = {"edges": edges.tolist(), "p": (pl / pl.sum()).tolist()}
json.dump(out, open("p2g/rewards/style_bands.json", "w"), indent=1)
print(len(rows), json.dumps(out["bands"]))
