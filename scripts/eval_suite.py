"""Evaluation suite for one system on POP909-CL test (and GAPS test). Writes results/<system>.json.

--system b1|b2                      rule baselines
--ckpt PATH --mode full|none        model with/without constrained decoding
--rerank G                          best-of-G reranking with the rule-based reward (B3)
"""
import argparse
import json
import random
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from p2g.evaluate import aggregate, difficulty_monotonicity, idiom_distance  # noqa: E402
from p2g.runner import load_model, load_split, run, score_many  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True)
ap.add_argument("--ckpt", default=None)
ap.add_argument("--mode", default="full")
ap.add_argument("--rerank", type=int, default=0)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--n_cond", type=int, default=200)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--parts", default="base,cond,gaps")
ap.add_argument("--lock", action="store_true", help="melody lock in decoding (content melody pitch class forced)")
args = ap.parse_args()

tok = Tokenizer()
rng = random.Random(123)
pop_test = rng.sample(load_split("pop909", "test"), args.n)
cond_set = pop_test[:args.n_cond]
gaps_test = load_split("gaps", "test")
ref_rows = score_many([(x, tok.encode_target(x["tab"]), {}) for x in gaps_test])  # real tabs (Upper)

T3_PROFILES = {"span60": {"span": "60"}, "span70_nobarre": {"span": "70", "barre": "no"},
               "span80_fret7": {"span": "80", "maxfret": "7"},
               "tight": {"span": "60", "barre": "no", "maxfret": "5"}}
LEVELS = ["beg", "int", "adv"]

model = None
if args.ckpt:
    model, _ = load_model(args.ckpt)


def _rule(a):
    from p2g.baselines import baseline_ids
    x, shapes = a
    return baseline_ids(Tokenizer(), x, shapes)


def system_rows(samples, conds, G):
    """Returns rows (len = len(samples) * G) and groups."""
    if args.system in ("b1", "b2"):
        with get_context("fork").Pool(28) as p:
            ids = p.map(_rule, [(x, args.system == "b2") for x in samples])
        rows = score_many([(x, i, c) for x, i, c in zip(samples, ids, conds)])
        rows = [r for r in rows for _ in range(G)]
        return rows, [list(range(i * G, (i + 1) * G)) for i in range(len(samples))]
    if args.rerank:
        R = args.rerank
        rows, _, _ = run(model, tok, samples, conds, mode=args.mode, G=G * R, temperature=args.temperature,
                         lock=args.lock)
        out = []
        for i in range(len(samples)):
            for g in range(G):
                cand = rows[(i * G + g) * R:(i * G + g + 1) * R]
                out.append(max(cand, key=lambda r: r["total"]))
        return out, [list(range(i * G, (i + 1) * G)) for i in range(len(samples))]
    rows, groups, _ = run(model, tok, samples, conds, mode=args.mode, G=G, temperature=args.temperature, lock=args.lock)
    return rows, groups


def clean(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


res = {"system": args.system, "ckpt": args.ckpt, "mode": args.mode, "rerank": args.rerank, "lock": args.lock}
parts = args.parts.split(",")
if "base" in parts:  # E3 / E4 / E7: unconditioned arrangement quality + stability
    rows, groups = system_rows(pop_test, [{}] * len(pop_test), args.G)
    a = aggregate(rows, groups)
    a.update(idiom_distance([r for r in rows if r.get("gate") == 1.0], ref_rows))
    res["base"] = clean(a)
    print("base", json.dumps(res["base"]), flush=True)
if "cond" in parts:  # E5: T2 difficulty + T3 hand profiles
    G = max(2, args.G // 2)
    res["T2"], by_level = {}, {}
    for lv in LEVELS:
        rows, groups = system_rows(cond_set, [{"diff": lv}] * len(cond_set), G)
        by_level[lv] = rows
        res["T2"][lv] = clean(aggregate(rows, groups))
    res["T2"]["monotonicity"] = difficulty_monotonicity(by_level)
    res["T2"]["csr"] = float(np.mean([res["T2"][lv].get("csr_diff", 0) for lv in LEVELS]))
    res["T3"] = {}
    for name, c in T3_PROFILES.items():
        rows, groups = system_rows(cond_set, [c] * len(cond_set), G)
        res["T3"][name] = clean(aggregate(rows, groups))
    res["T3"]["csr"] = float(np.mean([res["T3"][k].get("csr_hand", 0) for k in T3_PROFILES]))
    print("T2", json.dumps({lv: {k: res["T2"][lv].get(k) for k in ("csr_diff", "D", "CC", "MA")} for lv in LEVELS}),
          "mono", res["T2"]["monotonicity"], flush=True)
    print("T3", json.dumps({k: {m: res["T3"][k].get(m) for m in ("csr_hand", "CC", "MA", "PR")} for k in T3_PROFILES}),
          flush=True)
if "gaps" in parts and args.system not in ("b1", "b2"):  # E2 reconstruction + E6 domain gap (guitar-derived content)
    rows, groups, gens = run(model, tok, gaps_test, [{}] * len(gaps_test), mode=args.mode, G=1, greedy=True)
    f1s, accs = [], []
    for x, g in zip(gaps_test, gens):
        tab, err = tok.decode_tab(g, x["tab"].bars, x["tab"].tuning, x["tab"].tempo)
        if tab is None:
            f1s.append(0.0)
            accs.append(0.0)
            continue
        ref = {(round(n.onset * 12), n.pitch): (n.string, n.fret) for n in x["tab"].notes}
        hyp = {(round(n.onset * 12), n.pitch): (n.string, n.fret) for n in tab.notes}
        tp = len(set(ref) & set(hyp))
        p, r = tp / max(len(hyp), 1), tp / max(len(ref), 1)
        f1s.append(2 * p * r / (p + r) if tp else 0.0)
        accs.append(sum(ref[k] == hyp[k] for k in set(ref) & set(hyp)) / max(tp, 1))
    a = aggregate(rows)
    a.update(recon_note_f1=float(np.mean(f1s)), tab_accuracy=float(np.mean(accs)))
    res["gaps"] = clean(a)
    print("gaps", json.dumps({k: res["gaps"].get(k) for k in ("recon_note_f1", "tab_accuracy", "MA", "CA", "PR", "base")}))
ref_a = aggregate(ref_rows)
res["upper_gaps_real"] = clean({k: ref_a[k] for k in ("PR", "MA", "CA", "CC", "base", "D")})
json.dump(res, open(f"results/{args.system}.json", "w"), indent=1)
