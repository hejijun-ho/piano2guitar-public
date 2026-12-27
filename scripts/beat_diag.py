"""Beat-grid diagnostic on the 30-song e2e set (renders cached by e2e_audio.py in out/e2e_audio).

Audio e2e loses MA .038 between oracle beats and the tracked+refined grid (12-14). This script measures the grid itself
against the oracle (constant tempo from t = 0, downbeat at 0) for several trackers, so the beat stage can be improved
without running the full arranger:

  beat_err_ms   median |estimated beat - nearest oracle beat|
  beat_ok       share of estimated beats within 35 ms of an oracle beat (a 16th at 100 BPM is 150 ms)
  bar_ok        estimated downbeats fall on oracle downbeats (bar phase right)
  q_err         median |quarter position of transcribed onsets on the estimated grid - on the oracle grid|, in quarters
                (what the arranger actually sees; drift and phase errors both show up here)

  python scripts/beat_diag.py [--n 30] [--variants refine,hop128,smooth8,fit]
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2g import e2e  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--bars", type=int, default=32)
ap.add_argument("--work", default="out/e2e_audio")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--variants", default="track,refine,hop128,smooth8,fit")
ap.add_argument("--out", default="results/beat_diag.json")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
args = ap.parse_args()


def track(path, hop=512):
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop, units="frames")
    return librosa.frames_to_time(frames, sr=sr, hop_length=hop)


def smooth(bt, w=8):
    """local linear fit over +-w beats: removes frame-quantisation jitter, keeps slow tempo changes."""
    bt = np.asarray(bt, float)
    i = np.arange(len(bt), dtype=float)
    out = np.empty_like(bt)
    for k in range(len(bt)):
        a, b = max(0, k - w), min(len(bt), k + w + 1)
        p = np.polyfit(i[a:b], bt[a:b], 1)
        out[k] = np.polyval(p, i[k])
    return out


def fit(bt):
    """single global line (constant tempo) - an upper bound for the renders, not a general method."""
    i = np.arange(len(bt), dtype=float)
    p = np.polyfit(i, bt, 1)
    return np.polyval(p, i)


def grid(variant, wav, pm):
    if variant == "track":
        return track(wav)
    if variant == "refine":
        return e2e.refine_beats(track(wav), pm)[0]
    if variant == "hop128":
        return e2e.refine_beats(track(wav, 128), pm)[0]
    if variant == "smooth8":
        return e2e.refine_beats(smooth(track(wav, 128)), pm)[0]
    if variant == "refine_smooth8":  # the deployed grid (12-14): refine, then the +-8-beat local linear fit
        return e2e.smooth_beats(e2e.refine_beats(track(wav), pm)[0], 8)
    if variant == "chordmix":
        g, info = e2e.refine_beats(track(wav), pm)
        p0 = info.get("bar_phase", 0)
        prior = [info["phase_scores"][(p0 + q) % 4] for q in range(4)] if info.get("phase_scores") else None
        return e2e.chord_bar_phase(pm, e2e.smooth_beats(g, 8), CX, "change", prior=prior)[0]
    if variant in ("chordconf", "chordchange"):  # deployed grid, then the bar phase re-picked by the chord model
        g = e2e.smooth_beats(e2e.refine_beats(track(wav), pm)[0], 8)
        return e2e.chord_bar_phase(pm, g, CX, "conf" if variant == "chordconf" else "change")[0]
    if variant == "fit":
        return e2e.refine_beats(fit(track(wav, 128)), pm)[0]
    raise ValueError(variant)


def measure(bt, spq, onsets, dur):
    bt = np.asarray(bt, float)
    bt_in = bt[(bt >= -1e-6) & (bt <= dur)]
    ob = np.arange(0, dur + spq, spq)
    d = np.abs(bt_in[:, None] - ob[None, :]).min(1)
    # downbeats of the estimated grid: bt[0], bt[4], ... (score_from_midi_seconds treats index 0 as a downbeat)
    db = bt[::4]
    db = db[(db >= -1e-6) & (db <= dur)]
    bar_ok = float(np.mean(np.abs(((db + 0.5 * spq) % (4 * spq)) - 0.5 * spq) < 0.25 * spq)) if len(db) else 0.0
    ext = np.concatenate([bt, bt[-1] + np.median(np.diff(bt)) * np.arange(1, 65)])
    q_est = np.interp(onsets, ext, np.arange(len(ext), dtype=float))
    # the estimated grid's quarter 0 is bt[0]; align to the oracle's quarter numbering by the bar offset of bt[0]
    off = np.round(bt[0] / spq / 4.0) * 4.0
    q_err = float(np.median(np.abs(q_est + off - onsets / spq)))
    # what the arranger sees: snapped onset slots (GRID = 12 per quarter) on this grid vs on the oracle grid, after
    # removing the best whole-beat offset. snap_mis = share of onsets that land in a different slot.
    from p2g.score import snap
    ob_ext = np.arange(0, dur + 65 * spq, spq)
    q_o = np.array([snap(max(x, 0.0)) for x in np.interp(onsets, ob_ext, np.arange(len(ob_ext), dtype=float))])
    q_v = np.array([snap(max(x, 0.0)) for x in q_est])
    k = float(np.round(np.median(q_v - q_o)))
    dq = q_v - k - q_o
    return {"beat_err_ms": round(float(np.median(d)) * 1000, 1), "beat_ok": round(float(np.mean(d < 0.035)), 3),
            "bar_ok": round(bar_ok, 3), "q_err": round(q_err, 4),
            "snap_mis": round(float(np.mean(np.abs(dq) > 1e-6)), 4), "snap_mis_big": round(float(np.mean(np.abs(dq) > 0.13)), 4)}


CX = None
if any(v.startswith("chord") for v in args.variants.split(",")):
    from p2g.chord_model import ChordExtractor
    CX = ChordExtractor(args.chord_ckpt, device=e2e.device())
items = list(pop909_items("test"))
random.Random(args.seed).shuffle(items)
variants = args.variants.split(",")
rows, done = [], 0
for sid, mid, csv in items:
    if done >= args.n:
        break
    ref = parse_pop909(mid, csv)
    if len(ref.bars) < max(args.bars, 8) or not ref.melody_track or not ref.chords:
        continue
    done += 1
    wav = os.path.join(args.work, f"{sid:03d}_piano.wav")
    if not os.path.exists(wav):
        print("missing render", wav, flush=True)
        continue
    pm = e2e.transcribe(wav)
    onsets = np.array(sorted(n.start for i in pm.instruments for n in i.notes))
    dur = float(onsets[-1]) if len(onsets) else 0.0
    spq = 60.0 / ref.tempo
    row = {"sid": sid, "tempo": ref.tempo}
    for v in variants:
        row[v] = measure(grid(v, wav, pm), spq, onsets, dur)
    rows.append(row)
    print(sid, {v: row[v] for v in variants}, flush=True)

summ = {v: {k: round(float(np.mean([r[v][k] for r in rows])), 4) for k in rows[0][v]} for v in variants}
print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "rows": rows}, open(args.out, "w"), indent=1)
