"""Does the T3 hand reward push the policy below what the constraint asks for (over-satisfaction)?

  python scripts/diag_hand.py --ckpt runs/mlp8k8/best.pt --n 64 --G 8

R_hand = exp(-C/(T c0)) when the hand profile is feasible rewards every bit of extra ease, so inside a group the
easiest arrangement wins even when a looser constraint (span80) would allow fuller voicings. Pixel Reasoner (Wang et
al. 2025, eq. 10) clips constraint terms so they act only while the constraint is violated. Offline, on the same
samples, we compare the group advantage under
  effort  current R_hand
  hinge   min(1, R_hand / play_hinge): effort up to the p75 real-tab level is free (same physics as play_mode hinge)
  ok      1[feasible]: pure constraint
by the within-group rank correlation of the total reward with D (difficulty) and with R_harm (chord recognisability),
and what the group-best sample looks like under each.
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
ap.add_argument("--ckpt", default="runs/mlp8k8/best.pt")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--hinge", type=float, default=0.9)
ap.add_argument("--out", default="results/diag_hand.json")
args = ap.parse_args()

cfg = RewardConfig(mel_strict=1.0, harm_chordrec=1.0, w_base={"mel": 1.0, "harm": 1.0, "play": 0.0, "tex": 0.4,
                                                               "idiom": 0.2})
tok = Tokenizer()
model, _ = load_model(args.ckpt)
dev = random.Random(1).sample(load_split("pop909", "dev"), args.n)
CONDS = {"T1": {}, "span60": {"span": "60"}, "span70_nobarre": {"span": "70", "barre": "no"},
         "span80_fret7": {"span": "80", "maxfret": "7"}, "tight": {"span": "60", "barre": "no", "maxfret": "5"}}
w = cfg.w_task["hand"]
res = {}
for name, cond in CONDS.items():
    rows, groups, _ = run(model, tok, dev, [cond] * len(dev), mode="grammar", G=args.G, cfg=cfg)
    out = {"D": float(np.mean([r["D"] for r in rows if r.get("gate") == 1.0])),
           "harm": float(np.mean([r["r_harm"] for r in rows if r.get("gate") == 1.0])),
           "CA": float(np.mean([r["CA"] for r in rows if r.get("gate") == 1.0])),
           "poly": float(np.mean([r["poly"] for r in rows if r.get("gate") == 1.0]))}
    modes = {"effort": lambda r: r.get("r_hand", 0.0), "hinge": lambda r: min(1.0, r.get("r_hand", 0.0) / args.hinge),
             "ok": lambda r: r.get("r_hand_ok", 0.0)} if cond else {"effort": lambda r: 0.0}
    for m, f in modes.items():
        cD, cH, bestD, bestH, bestCA, bestP = [], [], [], [], [], []
        for g in groups:
            rs = [rows[i] for i in g]
            if any(r.get("gate") != 1.0 for r in rs):
                continue
            tot = np.array([r["total"] - w * r.get("r_hand", 0.0) + w * f(r) for r in rs])
            D = np.array([r["D"] for r in rs])
            H = np.array([r["r_harm"] for r in rs])
            if tot.std() < 1e-9:
                continue
            if D.std() > 1e-9:
                cD.append(spearmanr(tot, D)[0])
            if H.std() > 1e-9:
                cH.append(spearmanr(tot, H)[0])
            k = int(tot.argmax())
            bestD.append(D[k])
            bestH.append(H[k])
            bestCA.append(rs[k]["CA"])
            bestP.append(rs[k]["poly"])
        out[m] = {"rho_total_D": float(np.nanmean(cD)), "rho_total_harm": float(np.nanmean(cH)),
                  "best_D": float(np.mean(bestD)), "best_harm": float(np.mean(bestH)),
                  "best_CA": float(np.mean(bestCA)), "best_poly": float(np.mean(bestP)), "groups": len(bestD)}
    res[name] = out
    print(name, json.dumps(out), flush=True)
json.dump(res, open(args.out, "w"), indent=1)
