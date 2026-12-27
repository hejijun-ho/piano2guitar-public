"""Which hand model do real guitarists follow? Fit the physical parameters of the fingering cost to GAPS tabs.

Same setting as scripts/fingering_bench.py: given the exact notes of a real tab, the B1 dynamic programme chooses
strings/frets; tab accuracy = share of notes on the same string as the human. We grid-search the interpretable
parameters of that cost on GAPS **val**, then report the best setting on **test**:
  move_cost   cost per 10 mm of index-finger travel          (how much players avoid shifting)
  low_bias    cost per fret of hand position                 (preference for low positions / open strings)
  s_comf      comfortable span in mm (above it, cost grows)  (how far players stretch without penalty)
  v_free      hand speed in mm/s above which travel is penalised quadratically
Path-difference learning (Radisavljevic & Driessen 2004) fits the same kind of weights by gradient steps; a grid is
enough for four parameters and keeps the result interpretable.
"""
import itertools
import json
import sys
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from p2g.baselines import _assignments, fingering_dp  # noqa: E402
from p2g.rewards.fingering import default_profile  # noqa: E402
from p2g.runner import load_split  # noqa: E402
from p2g.score import TabNote  # noqa: E402

sys.path.insert(0, "scripts")
from fingering_bench import acc  # noqa: E402


def refit(tab, hp, low_bias):
    by_on: dict = {}
    for n in tab.notes:
        by_on.setdefault(n.onset, []).append(n)
    groups = []
    for on in sorted(by_on):
        ns = sorted(by_on[on], key=lambda n: n.pitch)
        cands = [([(s, f, n.pitch, n.dur) for (s, f), n in zip(combo, ns)], 0.0)
                 for combo in _assignments([n.pitch for n in ns], hp, tab.capo, tab.tuning)[:40]]
        groups.append((on, cands or [([(n.string, n.fret, n.pitch, n.dur) for n in ns], 0.0)]))
    chosen = fingering_dp(groups, tab.tempo, hp, low_bias)
    return [TabNote(on, d, s, f, p) for on, ns in chosen for s, f, p, d in ns]


def score(args):
    params, xs = args
    hp0 = default_profile()
    hp = replace(hp0, move_cost=params["move_cost"], s_comf=hp0.s_comf * params["s_comf_x"],
                 v_free=hp0.v_free * params["v_free_x"])
    ok = tot = 0
    for x in xs:
        t = x["tab"]
        try:
            from p2g.score import Tab
            hyp = Tab(refit(t, hp, params["low_bias"]), t.bars, t.tuning, t.capo, t.tempo)
            a, b = acc(t, hyp)
        except Exception:  # noqa: BLE001
            a, b = 0, len(t.notes)
        ok += a
        tot += b
    return ok / max(tot, 1)


if __name__ == "__main__":
    val, test = load_split("gaps", "val"), load_split("gaps", "test")
    grid = [dict(zip(("move_cost", "low_bias", "s_comf_x", "v_free_x"), v)) for v in itertools.product(
        (0.0, 0.01, 0.02, 0.05, 0.1, 0.2), (0.0, 0.01, 0.02, 0.05, 0.1, 0.2), (0.8, 1.0, 1.25), (0.5, 1.0, 2.0))]
    with get_context("fork").Pool(8) as p:
        accs = p.map(score, [(g, val) for g in grid], chunksize=2)
    order = np.argsort(accs)[::-1]
    best = grid[order[0]]
    hand = {"move_cost": 0.02, "low_bias": 0.05, "s_comf_x": 1.0, "v_free_x": 1.0}  # our hand-set B1 / R_play
    with get_context("fork").Pool(2) as p:
        t_best, t_hand = p.map(score, [(best, test), (hand, test)])
    # sensitivity: val accuracy when one parameter moves away from the best setting
    sens = {k: {str(g[k]): round(a, 4) for g, a in zip(grid, accs)
                if all(g[j] == best[j] for j in best if j != k)} for k in best}
    out = {"top5_val": [{**grid[i], "val_acc": round(accs[i], 4)} for i in order[:5]],
           "best": best, "test_acc_best": round(t_best, 4), "test_acc_handset": round(t_hand, 4),
           "sensitivity_val": sens, "s_comf_mm": default_profile().s_comf, "v_free_mm_s": default_profile().v_free}
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/fit_hand.json", "w"), indent=1)
