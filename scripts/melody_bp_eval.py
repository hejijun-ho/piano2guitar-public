"""Melody extractors on REAL transcriptions (data/processed/bp_pop909.pkl, Basic Pitch on FluidSynth renders) vs
the human MELODY track: note F1 with pitch exact and onset within 1/8 beat, per 8-bar window (non-overlapping), with
oracle tempo (isolates the melody-picking step from beat tracking).
Usage: python scripts/melody_bp_eval.py --split dev --ckpts runs/melody_ext3/best.pt,runs/melody_ext4n/best.pt"""
import argparse
import json
import pickle
import sys

sys.path.insert(0, ".")
from p2g.content import skyline  # noqa: E402
from p2g.data import NB, window_notes  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PNote, slice_bars, snap  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402


def bp_score_notes(entry, tempo):
    spq = 60.0 / tempo
    return [PNote(snap(s / spq), max(snap((e - s) / spq), 1 / 12), int(p)) for s, e, p, _ in entry["notes"]]


def tol_f1(pred, ref, tol=0.125):
    used, tp = set(), 0
    byp = {}
    for i, r in enumerate(ref):
        byp.setdefault(r.pitch, []).append(i)
    for p in pred:
        best = None
        for i in byp.get(p.pitch, []):
            if i not in used and abs(ref[i].onset - p.onset) <= tol:
                best = i
                break
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred), len(ref)


def windows(split, db, limit=None):
    out = []
    for sid, mid, csv in pop909_items(split):
        if sid not in db:
            continue
        ps = parse_pop909(mid, csv)
        tn = bp_score_notes(db[sid], ps.tempo)
        for i0 in range(0, len(ps.bars) - NB + 1, NB):
            notes = window_notes(tn, ps.bars, i0, i0 + NB)
            mel = window_notes(ps.melody_track, ps.bars, i0, i0 + NB)
            if len(notes) >= 8 and mel:
                out.append((notes, slice_bars(ps.bars, i0, i0 + NB), mel))
        if limit and len(out) >= limit:
            break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ckpts", default="runs/melody_ext3/best.pt")
    ap.add_argument("--data", default="data/processed/bp_pop909.pkl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    db = pickle.load(open(args.data, "rb"))
    W = windows(args.split, db)
    res = {"split": args.split, "windows": len(W)}

    def score(preds):
        t = [tol_f1(p, m) for p, (_, _, m) in zip(preds, W)]
        tp, npred, nref = map(sum, zip(*t))
        P, R = tp / max(npred, 1), tp / max(nref, 1)
        return {"F1": round(2 * P * R / max(P + R, 1e-9), 4), "P": round(P, 4), "R": round(R, 4),
                "notes_per_window": round(npred / len(W), 1)}

    res["skyline"] = score([skyline(n) for n, _, _ in W])
    res["human_notes_per_window"] = round(sum(len(m) for _, _, m in W) / len(W), 1)
    from p2g.melody_model import MelodyExtractor
    for ck in args.ckpts.split(","):
        mx = MelodyExtractor(ck)
        res[ck] = score(mx([(n, b) for n, b, _ in W]))
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
