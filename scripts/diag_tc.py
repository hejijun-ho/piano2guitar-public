"""Voicing fullness (tone coverage, p2g/rewards/total.py) per condition, to pick the indicator of the rate-gated bonus.

  python scripts/diag_tc.py --ckpts mlp8k8=runs/mlp8k8/best.pt,hand_rb=runs/hand_rb/best.pt --n 64 --G 8

Per model and condition: mean tone coverage TC, D, poly, CA, and the mean per-prompt rate of feasible samples with
TC >= each threshold (what --rb_metric tc would see), plus the within-group rank correlation of TC with D (does
"harder" mean "fuller" or only "higher on the neck"?).
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2g.rewards.total import RewardConfig  # noqa: E402
from p2g.runner import load_model, load_split, run  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", required=True)
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--out", default="results/diag_tc.json")
args = ap.parse_args()

cfg = RewardConfig(mel_strict=1.0, harm_chordrec=1.0, w_base={"mel": 1.0, "harm": 1.0, "play": 0.0, "tex": 0.4,
                                                               "idiom": 0.2})
tok = Tokenizer()
dev = random.Random(1).sample(load_split("pop909", "dev"), args.n)
CONDS = {"T1": {}, "span60": {"span": "60"}, "span80_fret7": {"span": "80", "maxfret": "7"},
         "tight": {"span": "60", "barre": "no", "maxfret": "5"}}
THR = (0.5, 0.6, 0.7, 0.8)
res = {}
for spec in args.ckpts.split(","):
    name, path = spec.split("=")
    model, _ = load_model(path)
    res[name] = {}
    for cn, cond in CONDS.items():
        rows, groups, _ = run(model, tok, dev, [cond] * len(dev), mode="grammar", G=args.G, cfg=cfg)
        ok = [r for r in rows if r.get("gate") == 1.0]
        tc = np.array([r["r_tc"] for r in ok])
        out = {"TC": float(tc.mean()), "TC_q": [float(np.quantile(tc, q)) for q in (0.1, 0.5, 0.9)],
               "D": float(np.mean([r["D"] for r in ok])), "poly": float(np.mean([r["poly"] for r in ok])),
               "CA": float(np.mean([r["CA"] for r in ok]))}
        feas = (lambda r: r.get("gate") == 1.0 and (not cond or r.get("r_hand_ok", 0.0) == 1.0))
        for th in THR:
            out[f"rate_{th}"] = float(np.mean([np.mean([feas(rows[i]) and rows[i]["r_tc"] >= th for i in g])
                                               for g in groups]))
        rho = []
        for g in groups:
            rs = [rows[i] for i in g if rows[i].get("gate") == 1.0]
            if len(rs) > 2:
                a, b = np.array([r["r_tc"] for r in rs]), np.array([r["D"] for r in rs])
                if a.std() > 1e-9 and b.std() > 1e-9:
                    rho.append(spearmanr(a, b)[0])
        out["rho_TC_D"] = float(np.nanmean(rho)) if rho else None
        res[name][cn] = out
        print(name, cn, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}),
              flush=True)
    del model
json.dump(res, open(args.out, "w"), indent=1)
