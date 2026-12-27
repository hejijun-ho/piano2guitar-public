"""Parse GAPS + POP909-CL into 4-bar windows, calibrate physics thresholds on GAPS train, annotate hindsight stats.
Outputs: data/processed/{gaps,pop909}.pkl, configs/physics.json"""
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
from p2g.content import extract  # noqa: E402
from p2g.data import NB, content_of_tab, find_repeat, melody_key, tab_physical_stats, window_notes, window_tab  # noqa: E402
from p2g.guitar import fret_mm  # noqa: E402
from p2g.musicxml_tab import parse_tab  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.rewards import fingering as F  # noqa: E402
from p2g.score import slice_bars  # noqa: E402
from p2g.splits import DATA, gaps_items, pop909_items  # noqa: E402

OUT = f"{DATA}/processed"


TRAIN_STRIDE = int(os.environ.get("P2G_TRAIN_STRIDE", 2))
KEEP_PHYSICS = os.environ.get("P2G_KEEP_PHYSICS") == "1"


def gaps_piece(item):
    pid, path, split, tempo = item
    tab = parse_tab(path, tempo)
    tab.tempo = tempo
    stride = TRAIN_STRIDE if split == "train" else NB
    res = []
    for i0 in range(0, max(1, len(tab.bars) - NB + 1), stride):
        i1 = min(i0 + NB, len(tab.bars))
        w = window_tab(tab, i0, i1)
        if len(w.notes) < 4 or any(b.length > 8 for b in w.bars):
            continue
        prev = window_tab(tab, i0 - 1, i0) if i0 > 0 else None
        res.append({"id": pid, "split": split, "i0": i0, "tab": w, "prev": prev, "content": content_of_tab(w)})
    keys = [melody_key(x["content"]) for x in res]
    starts = [x["i0"] for x in res]
    ends = [x["i0"] + NB for x in res]
    for k, x in enumerate(res):
        j = find_repeat(keys, starts, ends, k)
        x["rep_i0"] = res[j]["i0"] if j is not None else None
    return res


def pop_piece(item):
    sid, mid, csv = item
    ps = parse_pop909(mid, csv)
    from p2g.splits import pop909_split
    res = []
    for k, i0 in enumerate(range(0, len(ps.bars) - NB + 1, NB)):
        bars = slice_bars(ps.bars, i0, i0 + NB)
        notes = window_notes(ps.notes, ps.bars, i0, i0 + NB)
        if len(notes) < 8 or any(b.length > 8 for b in bars):
            continue
        res.append({"id": sid, "split": pop909_split(sid), "i0": i0, "notes": notes, "bars": bars,
                    "tempo": ps.tempo, "content": extract(notes, bars),
                    "gt_chords": [(c[0] - ps.bars[i0].start, c[1], c[2]) for c in ps.chords]})
    keys = [melody_key(x["content"]) for x in res]
    starts = [x["i0"] for x in res]
    ends = [x["i0"] + NB for x in res]
    for k, x in enumerate(res):
        j = find_repeat(keys, starts, ends, k)
        x["rep_i0"] = res[j]["i0"] if j is not None else None
        x["prev_i0"] = res[k - 1]["i0"] if k > 0 and res[k - 1]["i0"] == x["i0"] - NB else None
    return res


def spans_of(x):
    out = []
    for _, g in F.time_points(x["tab"]):
        fr = [f for _, f, op in g if not op]
        if len(fr) >= 2:
            out.append(float(fret_mm(max(fr)) - fret_mm(min(fr))))
    return out


def vit_speeds(x):
    hp = F.HandProfile(s_comf=1e9, s_max=1e9, v_free=1e9)
    return F.viterbi(x["tab"], hp).speeds


def vit_full(x):
    fr = F.viterbi(x["tab"])
    st = tab_physical_stats(x["tab"], fr)
    st.update(cost=fr.cost, T=fr.T, D=F.difficulty(fr), feasible=fr.feasible_rate)
    return st


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(32) as pool:
        gaps = [w for ws in pool.map(gaps_piece, gaps_items()) for w in ws]
        print("gaps windows", len(gaps), {s: sum(x["split"] == s for x in gaps) for s in ("train", "val", "test")},
              "with rep", sum(x["rep_i0"] is not None for x in gaps), flush=True)
        train = [x for x in gaps if x["split"] == "train"]
        if KEEP_PHYSICS:
            from p2g.data import level_of
            for x, st in zip(gaps, pool.map(vit_full, gaps)):
                x["stats"] = st
                x["stats"]["level"] = level_of(st["D"], json.load(open("configs/physics.json")))
            out = f"{OUT}/gaps_stride{TRAIN_STRIDE}.pkl"
            pickle.dump(gaps, open(out, "wb"))
            print("wrote", out)
            sys.exit(0)
        spans = np.concatenate([np.array(s) for s in pool.map(spans_of, train) if s])
        ph = {"s_comf": float(np.percentile(spans, 75)), "s_max": float(np.percentile(spans, 99.5))}
        speeds = np.concatenate([np.array(s) for s in pool.map(vit_speeds, train) if s])
        ph["v_free"] = float(np.percentile(speeds[speeds > 0], 95))
        print("spans pct", np.percentile(spans, [50, 75, 95, 99, 99.5]), "speeds pct",
              np.percentile(speeds[speeds > 0], [50, 90, 95, 99]), flush=True)
        json.dump(ph, open("configs/physics.json", "w"), indent=1)
        F._PHYS = None
        stats = pool.map(vit_full, gaps)
        for x, st in zip(gaps, stats):
            x["stats"] = st
        tr = [st for x, st in zip(gaps, stats) if x["split"] == "train"]
        cpt = np.array([s["cost"] / max(s["T"], 1) for s in tr])
        ph["c0"] = float(max(np.percentile(cpt, 75) / -np.log(0.9), 0.02))
        D = np.array([s["D"] for s in tr])
        ph["d_q33"], ph["d_q67"] = float(np.percentile(D, 33.3)), float(np.percentile(D, 66.7))
        ph["d_sigma"] = (ph["d_q67"] - ph["d_q33"]) / 2
        ph["gaps_feasible_rate"] = float(np.mean([s["feasible"] for s in tr]))
        print("physics", ph, flush=True)
        json.dump(ph, open("configs/physics.json", "w"), indent=1)
        from p2g.data import level_of
        for x in gaps:
            x["stats"]["level"] = level_of(x["stats"]["D"], ph)
        pickle.dump(gaps, open(f"{OUT}/gaps.pkl", "wb"))
        pop = [w for ws in pool.map(pop_piece, list(pop909_items())) for w in ws]
        print("pop909 segments", len(pop), {s: sum(x["split"] == s for x in pop) for s in ("train", "dev", "test")},
              "with rep", sum(x["rep_i0"] is not None for x in pop), flush=True)
        pickle.dump(pop, open(f"{OUT}/pop909.pkl", "wb"))
