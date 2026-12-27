"""Unsteady playing (beginner-like timing), end to end: does a better beat tracker clean up the input before the
melody / chord extractors?

    python scripts/e2e_unsteady.py --n 16 --bars 32 --out results/e2e_unsteady.json

For POP909 test songs (first N bars), warp the clean MIDI in time at three levels (simulated, not measured from real
beginners; all numbers below are illustrative and NOT tuned):
  clean     no change
  mild      tempo drift (per-beat log-tempo AR(1): coef .9, sd .03) + onset jitter sd 20 ms
  beginner  drift sd .06 + jitter 40 ms + a hesitation of .25-1 beat before 15% of bar lines
Log-tempo is clipped to +-ln 1.3 (at most 30% faster or slower than the written tempo).

Then arrange each warped performance with the deployed models and these input front ends:
  midi_nominal   warped MIDI read on the written tempo (what scripts/arrange.py does with a MIDI file today)
  midi_pm2s      beats + downbeats from PM2S (Liu et al., ISMIR 2022; MIT) on the warped MIDI
  midi_oracle    the true warped beat times (upper bound)
  audio_current  rendered audio -> Basic Pitch -> librosa beats + refine + smooth (deployed demo setting)
  audio_beatthis rendered audio -> Basic Pitch -> beat_this beats + downbeats (Foscarin et al., ISMIR 2024; MIT)
  audio_oracle   Basic Pitch + the true warped beat times (upper bound)
Every output is mapped back (its beat grid -> performance seconds -> un-warp -> written grid) and scored against the
POP909 human melody track and chord labels (MA_h, CA_h, as in scripts/e2e_audio.py), plus beat F-measure of the
front end's grid against the true warped beats (mir_eval, +-70 ms).
Needs the conda env p2g_beat (p2g_e2e + beat_this + torchaudio + mir_eval) and PM2S cloned at $PM2S_DIR.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pretty_midi

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.environ.get("PM2S_DIR", os.path.expanduser("~/ext/PM2S")))
from p2g import e2e  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PianoScore  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402

LEVELS = {"clean": dict(sd=0.0, jit=0.0, p_pause=0.0), "mild": dict(sd=0.03, jit=0.020, p_pause=0.0),
          "beginner": dict(sd=0.06, jit=0.040, p_pause=0.15)}
AR, CLIP, PAUSE = 0.9, np.log(1.3), (0.25, 1.0)


def make_warp(n_beats: int, spq: float, lv: dict, rng: np.random.Generator):
    """Performance time of every written beat; returns (P, W, Winv) with P[k] = seconds of beat k."""
    lr, d = 0.0, []
    for k in range(n_beats):
        lr = float(np.clip(AR * lr + rng.normal(0, lv["sd"]), -CLIP, CLIP)) if lv["sd"] else 0.0
        dur = spq / np.exp(lr)
        if lv["p_pause"] and (k + 1) % 4 == 0 and rng.random() < lv["p_pause"]:
            dur += spq * rng.uniform(*PAUSE)
        d.append(dur)
    P = np.concatenate([[0.0], np.cumsum(d)])
    K = np.arange(len(P), dtype=float)
    W = lambda t: float(np.interp(t / spq, K, P, right=P[-1] + (t / spq - K[-1]) * spq))  # noqa: E731
    Winv = lambda s: float(np.interp(s, P, K, right=K[-1] + (s - P[-1]) / spq)) * spq  # noqa: E731
    return P, W, Winv


def warp_midi(src: str, dst: str, seconds: float, W, jit: float, rng: np.random.Generator):
    pm = pretty_midi.PrettyMIDI(src)
    out = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=0)
    for i in pm.instruments:
        if i.is_drum:
            continue
        for n in i.notes:
            if n.start >= seconds:
                continue
            s, e = W(n.start), W(min(n.end, seconds + 1.0))
            dj = rng.normal(0, jit) if jit else 0.0
            s2 = max(s + dj, 0.0)
            inst.notes.append(pretty_midi.Note(n.velocity, n.pitch, s2, max(e + dj, s2 + 0.03)))
    inst.notes.sort(key=lambda n: (n.start, n.pitch))
    out.instruments.append(inst)
    out.write(dst)
    return out


from p2g.frontend import BPM_RANGE, fix_beats, grid  # noqa: E402,F401  (moved to p2g/frontend.py)


_PM2S, _BT = {}, {}


def pm2s_beats(mid_path: str):
    if not _PM2S:
        from pm2s.features.beat import RNNJointBeatProcessor
        _PM2S["p"] = RNNJointBeatProcessor()
    out = _PM2S["p"].process(mid_path)
    return (out[0], out[1]) if isinstance(out, tuple) else (out, None)


def beatthis_beats(wav_path: str):
    if not _BT:
        from beat_this.inference import File2Beats
        _BT["f"] = File2Beats(checkpoint_path="final0", device="cuda" if e2e.device() == "cuda" else "cpu", dbn=False)
    b, d = _BT["f"](wav_path)
    return np.asarray(b), np.asarray(d)


def beat_f(ref_P: np.ndarray, est: np.ndarray, t_end: float) -> float:
    import mir_eval
    r = ref_P[(ref_P >= 0) & (ref_P <= t_end)]
    e = np.asarray(est)[(np.asarray(est) >= 0) & (np.asarray(est) <= t_end)]
    return round(float(mir_eval.beat.f_measure(r, e, f_measure_threshold=0.07)), 4)


def cut(ps: PianoScore, nb: int) -> PianoScore:
    end = ps.bars[nb - 1].start + ps.bars[nb - 1].length
    keep = lambda ns: [n for n in ns if n.onset < end - 1e-6]  # noqa: E731
    return PianoScore(keep(ps.notes), ps.bars[:nb], ps.tempo, [c for c in ps.chords if c[0] < end],
                      keep(ps.melody_track), ps.meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
    ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
    ap.add_argument("--melody_thr", type=float, default=0.08)
    ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--levels", default="clean,mild,beginner")
    ap.add_argument("--modes", default="midi_nominal,midi_pm2s,midi_oracle,audio_current,audio_beatthis,audio_oracle")
    ap.add_argument("--work", default="out/e2e_unsteady")
    ap.add_argument("--out", default="results/e2e_unsteady.json")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)

    items = list(pop909_items("test"))
    random.Random(args.seed).shuffle(items)
    levels, modes = args.levels.split(","), args.modes.split(",")
    e2e.get_model(args.ckpt)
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
            rng = np.random.default_rng(1000 * sid + li)
            P, W, Winv = make_warp(n_beats, spq, LEVELS[lvn], rng)
            tag = f"{sid:03d}_{lvn}"
            wmid, wwav = os.path.join(args.work, tag + ".mid"), os.path.join(args.work, tag + ".wav")
            pmw = warp_midi(mid, wmid, seconds, W, LEVELS[lvn]["jit"], rng)
            e2e.render(wmid, wwav, program=0)
            t_end = W(seconds)
            row = {"sid": sid, "level": lvn, "tempo": ref.tempo, "bars": len(ref.bars), "perf_seconds": round(t_end, 1)}
            tr = None
            for mode in modes:
                t0 = time.time()
                try:
                    if mode.startswith("audio") and tr is None:
                        tr = e2e.transcribe(wwav)
                    if mode == "midi_nominal":
                        g = np.arange(0, t_end + 8 * spq, spq)
                        ps = e2e.score_from_midi_seconds(pmw, g)
                    elif mode == "midi_pm2s":
                        b, d = pm2s_beats(wmid)
                        g = grid(b, d)
                        ps = e2e.score_from_midi_seconds(pmw, g)
                    elif mode == "midi_oracle":
                        g = P
                        ps = e2e.score_from_midi_seconds(pmw, g)
                    elif mode == "audio_current":
                        ps, info = e2e.load_input(wwav, beats="track_refine_smooth")
                        g = np.asarray(ps.meta["beat_times"])
                    elif mode == "audio_beatthis":
                        b, d = beatthis_beats(wwav)
                        g = grid(b, d)
                        ps = e2e.score_from_midi_seconds(tr, g)
                    elif mode == "audio_oracle":
                        g = P
                        ps = e2e.score_from_midi_seconds(tr, g)
                    else:
                        raise ValueError(mode)
                    ps = PianoScore(ps.notes, ps.bars, ps.tempo, [], [], ps.meta)
                    tab, segs, picks, rep = e2e.arrange_score(ps, args.ckpt, {}, G=args.G, chord_ckpt=args.chord_ckpt,
                                                              melody_ckpt=args.melody_ckpt, melody_thr=args.melody_thr,
                                                              beam=args.beam, oct_w=1.0)
                    sec = e2e.seconds_of(ps, {})
                    oq = e2e.notes_to_ref_grid(tab.notes, lambda q: Winv(sec(q)), ref)
                    sc = dict(e2e.content_scores(ref, oq), **e2e.listener_song(ref, oq))
                    sc["beat_F"] = beat_f(P, g, t_end)
                except Exception as ex:  # a failed front end counts as a failure, not as a missing row
                    sc = {"error": f"{type(ex).__name__}: {ex}"[:200]}
                sc["seconds"] = round(time.time() - t0, 1)
                row[mode] = sc
                print(sid, lvn, mode, json.dumps(sc), flush=True)
            rows.append(row)
        done += 1
        json.dump({"args": vars(args), "rows": rows}, open(args.out, "w"), indent=1)

    summ = {}
    for lvn in levels:
        for mode in modes:
            vals = [r[mode] for r in rows if r["level"] == lvn and mode in r]
            s = {k: round(float(np.mean([v[k] for v in vals if v.get(k) is not None])), 4)
                 for k in ("MA_h", "CA_h", "beat_F", "lis_top", "lis_sync") if any(v.get(k) is not None for v in vals)}
            s["errors"] = sum("error" in v for v in vals)
            summ[f"{lvn}/{mode}"] = s
    json.dump({"args": vars(args), "levels": LEVELS, "summary": summ, "rows": rows}, open(args.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))
