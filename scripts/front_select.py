"""Partial timing reduction: how straight should the beat grid be, and can the input tell us?

    python scripts/front_select.py --split dev --n 40 --out results/front_select_dev.json

For POP909 songs (first N bars) warped at several unsteadiness levels (same simulator as scripts/e2e_unsteady.py;
levels are illustrative, NOT measured on real players), build the beat grid in several ways, from "constant tempo"
to "follow every tracked beat":
  MIDI : nominal (written tempo), pm2s_line (one straight line through PM2S beats = constant tempo, PM2S's estimate),
         pm2s_w16 / pm2s_w8 / pm2s_w4 (local linear fit over +-w beats), pm2s_raw
  audio: current (deployed: librosa + refine + smooth 8), bt_line, bt_w16, bt_w8, bt_w4, bt_raw (beat_this)
For each grid run the deployed learned melody extractor and chord recogniser and score them against the POP909 human
labels on the written grid (melody F1 at 1/8-beat onset tolerance; chord accuracy per written beat). No arranging:
this measures the cleanliness of the extracted content, which is what the timing front end is for.
Also records cheap input features a selector can use (no labels needed):
  (tracker beats are first made one metrical level by fix_beats; *_nofix = without that step)
  iv_cv     spread of the tracker's beat intervals after removing the slow tempo trend (local jitter)
  trend     range of the slow tempo curve (max/min of the 16-beat smoothed tempo, as a ratio)
  nom_fit   MIDI only: share of onsets within .06 beat of the nominal 16th grid (1 = played to a click)
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e_unsteady import LEVELS, beatthis_beats, cut, fix_beats, grid, make_warp, pm2s_beats, warp_midi  # noqa: E402
from p2g import e2e  # noqa: E402
from p2g.arrange import segments_of  # noqa: E402
from p2g.content import chord_index  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PianoScore, PNote  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--bars", type=int, default=32)
ap.add_argument("--levels", default="clean,slight,mild,beginner")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--melody_thr", type=float, default=0.08)
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--work", default="out/front_select")
ap.add_argument("--out", default="results/front_select_dev.json")
ap.add_argument("--seed", type=int, default=3)
args = ap.parse_args()
os.makedirs(args.work, exist_ok=True)
LEVELS = dict(LEVELS, slight=dict(sd=0.015, jit=0.010, p_pause=0.0))  # between clean and mild (illustrative)

from p2g.chord_model import ChordExtractor  # noqa: E402
from p2g.melody_model import MelodyExtractor  # noqa: E402

MX = MelodyExtractor(args.melody_ckpt, device=e2e.device())
MX.thr = args.melody_thr
CX = ChordExtractor(args.chord_ckpt, device=e2e.device())


def line(bt):
    k = np.arange(len(bt))
    a, b = np.polyfit(k, bt, 1)
    return a * k + b


def features(raw: np.ndarray) -> dict:
    iv = np.diff(np.asarray(raw, float))
    iv = iv[iv > 0]
    if len(iv) < 8:
        return {"iv_cv": None, "trend": None}
    liv = np.log(iv)
    k = 16
    slow = np.convolve(liv, np.ones(k) / k, mode="same") if len(liv) > k else np.full_like(liv, liv.mean())
    core = slice(k // 2, len(liv) - k // 2) if len(liv) > k + 2 else slice(None)
    return {"iv_cv": round(float(np.std((liv - slow)[core])), 4),
            "trend": round(float(np.exp(slow[core].max() - slow[core].min())), 4)}


def nom_fit(pm, spq: float) -> float:
    on = np.array([n.start for i in pm.instruments for n in i.notes]) / spq
    return round(float(np.mean(np.abs(on * 4 - np.round(on * 4)) / 4 < 0.06)), 4)


def score(ps: PianoScore, ref: PianoScore, Winv, W, spq: float) -> dict:
    """Extract (learned melody + chords) on ps, map to the written grid, score against the human labels."""
    sec = e2e.seconds_of(ps, {})
    segs = segments_of(ps)
    mel = MX([(s["notes"], s["bars"]) for s in segs])
    est = [PNote(Winv(sec(m.onset + s["start"])) / spq, m.dur, m.pitch) for s, m_ in zip(segs, mel) for m in m_]
    est = sorted({round(m.onset, 3): m for m in sorted(est, key=lambda m: m.pitch)}.values(), key=lambda m: m.onset)
    hm = sorted({m.onset: m for m in sorted(ref.melody_track, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)
    mf = e2e.tol_f1(hm, est, 0.125) if hm and est else 0.0
    from p2g.content import beat_grid
    labels = CX(ps.notes, ps.bars)
    starts = np.array([b[0] for b in beat_grid(ps.bars)])
    bt = np.asarray(ps.meta["beat_times"], float)
    idx = np.arange(len(bt), dtype=float)
    hit = tot = 0
    starts_ref = [c[0] for c in ref.chords]
    for k in range(int(sum(b.length for b in ref.bars))):
        j = int(np.searchsorted(starts_ref, k + 0.5, side="right")) - 1
        if j < 0 or ref.chords[j][1] is None:
            continue
        gt = chord_index(ref.chords[j][1], ref.chords[j][2])
        qps = float(np.interp(W((k + 0.5) * spq), bt, idx, right=idx[-1] + 1))
        i = int(np.searchsorted(starts, qps, side="right")) - 1
        tot += 1
        hit += 0 <= i < len(labels) and labels[i] == gt
    return {"mel_F": round(float(mf), 4), "chord_acc": round(hit / tot, 4) if tot else None}


items = list(pop909_items(args.split))
random.Random(args.seed).shuffle(items)
levels = args.levels.split(",")
rows, done = [], 0
for sid, mid, csv in items:
    if done >= args.n:
        break
    ref = parse_pop909(mid, csv)
    if len(ref.bars) < max(args.bars, 8) or not ref.melody_track or not ref.chords:
        continue
    ref = cut(ref, args.bars)
    spq = 60.0 / ref.tempo
    seconds = (ref.bars[-1].start + ref.bars[-1].length) * spq
    n_beats = int(round(seconds / spq)) + 8
    for li, lvn in enumerate(levels):
        t0 = time.time()
        rng = np.random.default_rng(1000 * sid + li)
        P, W, Winv = make_warp(n_beats, spq, LEVELS[lvn], rng)
        tag = f"{sid:03d}_{lvn}"
        wmid, wwav = os.path.join(args.work, tag + ".mid"), os.path.join(args.work, tag + ".wav")
        pmw = warp_midi(mid, wmid, seconds, W, LEVELS[lvn]["jit"], rng)
        e2e.render(wmid, wwav, program=0)
        t_end = W(seconds)
        row = {"sid": sid, "level": lvn, "tempo": ref.tempo, "nom_fit": nom_fit(pmw, spq)}
        b, d = pm2s_beats(wmid)
        row["pm2s"] = features(fix_beats(b))
        gp, gp0 = grid(b, d, fix=True), grid(b, d)
        tr = e2e.transcribe(wwav)
        bb, bd = beatthis_beats(wwav)
        row["bt"] = features(fix_beats(bb))
        gb, gb0 = grid(bb, bd, fix=True), grid(bb, bd)
        grids = {"nominal": ("m", np.arange(0, t_end + 8 * spq, spq)), "oracle_m": ("m", P),
                 "pm2s_line": ("m", line(gp)), "pm2s_w16": ("m", e2e.smooth_beats(gp, 16)),
                 "pm2s_w8": ("m", e2e.smooth_beats(gp, 8)), "pm2s_w4": ("m", e2e.smooth_beats(gp, 4)), "pm2s_raw": ("m", gp), "pm2s_nofix": ("m", gp0), "bt_nofix": ("a", gb0),
                 "bt_line": ("a", line(gb)), "bt_w16": ("a", e2e.smooth_beats(gb, 16)), "bt_w8": ("a", e2e.smooth_beats(gb, 8)),
                 "bt_w4": ("a", e2e.smooth_beats(gb, 4)), "bt_raw": ("a", gb), "oracle_a": ("a", P)}
        for name, (src, g) in grids.items():
            try:
                ps = e2e.score_from_midi_seconds(pmw if src == "m" else tr, g)
                row[name] = score(ps, ref, Winv, W, spq)
            except Exception as ex:
                row[name] = {"error": f"{type(ex).__name__}: {ex}"[:160]}
        try:
            ps, _ = e2e.load_input(wwav, beats="track_refine_smooth")
            row["current"] = score(ps, ref, Winv, W, spq)
        except Exception as ex:
            row["current"] = {"error": f"{type(ex).__name__}: {ex}"[:160]}
        row["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        rows.append(row)
    done += 1
    json.dump({"args": vars(args), "levels": LEVELS, "rows": rows}, open(args.out, "w"), indent=1)
json.dump({"args": vars(args), "levels": LEVELS, "rows": rows}, open(args.out, "w"), indent=1)
