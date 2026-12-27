"""Melody extractor in the MIDI-BERT-Piano metric: per-note melody vs non-melody accuracy over all piano notes
(MELODY + BRIDGE + PIANO tracks) of the POP909 test songs of our split, 4-bar windows; next to our melody F1.
Skyline for reference. Usage: python scripts/melody_acc.py runs/melody_ext3/best.pt [more ckpts]"""
import json
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from p2g.content import skyline  # noqa: E402
from p2g.data import NB, window_notes  # noqa: E402
from p2g.melody_model import MelodyExtractor  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import slice_bars  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402


def windows(item):
    sid, mid, csv = item
    ps = parse_pop909(mid, csv)
    out = []
    for i0 in range(0, len(ps.bars) - NB + 1, NB):
        notes = window_notes(ps.notes, ps.bars, i0, i0 + NB)
        if len(notes) < 8:
            continue
        mel = {(m.onset, m.pitch) for m in window_notes(ps.melody_track, ps.bars, i0, i0 + NB)}
        out.append((notes, slice_bars(ps.bars, i0, i0 + NB), mel))
    return out


def scores(wins, preds):
    tp = fp = fn = correct = total = 0
    for (notes, _, mel), pm in zip(wins, preds):
        pm = {(m.onset, m.pitch) for m in pm}
        allk = {(n.onset, n.pitch) for n in notes}
        tp += len(pm & mel)
        fp += len(pm - mel)
        fn += len(mel - pm)
        correct += sum((k in pm) == (k in mel) for k in allk)
        total += len(allk)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"note_acc": round(correct / total, 4), "F1": round(2 * p * r / max(p + r, 1e-9), 4),
            "P": round(p, 4), "R": round(r, 4), "notes": total}


if __name__ == "__main__":
    with get_context("fork").Pool(16) as pool:
        wins = [w for ws in pool.map(windows, list(pop909_items("test"))) for w in ws]
    out = {"windows": len(wins), "skyline": scores(wins, [skyline(n) for n, _, _ in wins])}
    for ck in sys.argv[1:]:
        mx = MelodyExtractor(ck)
        out[ck] = scores(wins, mx([(n, b) for n, b, _ in wins]))
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/melody_acc.json", "w"), indent=1)
