"""Timing front end for unsteady input (beginner-like playing): beat tracking -> one metrical level -> beat grid.

Chosen by scripts/front_select.py (POP909 dev 40 songs x 4 simulated unsteadiness levels; test 16 songs; levels are
illustrative, NOT measured on real players; results/front_select_{dev,test}.json):
  audio : beat_this beats + downbeats (Foscarin et al., ISMIR 2024; MIT) -> fix_beats -> grid. Never worse than the
          old librosa + refine + smooth grid at any level (test: melody F +.016 [+.008, +.024], chord +.017
          [+.009, +.025]), so no detector is needed.
  MIDI  : detector nom_fit = share of onsets within .06 beat of the file's own 16th grid. nom_fit >= NOM_TAU -> the
          file's tempo map is trusted (played to a click / quantised); otherwise PM2S beats + downbeats (Liu et al.,
          ISMIR 2022; MIT) -> fix_beats -> grid. Test: 64/64 segments routed correctly; vs always-nominal melody
          +.028 [+.016, +.040], chord +.038 [+.027, +.049], no loss on steady input.
  Partial smoothing of the fixed grid (+-4 / 8 / 16-beat local line, whole-song line) never beat the raw fixed grid.
Both trackers are optional: if a package is missing the old behaviour is used and info["frontend"] says so."""
from __future__ import annotations

import os
import sys

import numpy as np
import pretty_midi

BPM_RANGE = (70.0, 140.0)  # metrical-level prior: halve/double the tracker's median tempo into this octave (pop songs;
                           # POP909 tempos are mostly in it). A prior, NOT tuned.
NOM_TAU = 0.657  # midpoint of the dev gap between steady (min nom_fit .681) and unsteady (max .633) inputs
NOM_TOL = 0.06   # beats; onset counts as "on the 16th grid" within this (front_select.py; NOT tuned)


def fix_beats(beats: np.ndarray, period: float | None = None) -> np.ndarray:
    """Make a tracker's beats one metrical level: pick the period (median interval moved into BPM_RANGE, or the given
    one), split intervals of ~k periods into k beats, drop beats closer than half a period to the previous one."""
    b = np.sort(np.asarray(beats, float))
    if len(b) < 3:
        return b
    if period is None:
        period = float(np.median(np.diff(b)))
        while 60.0 / period < BPM_RANGE[0]:
            period /= 2
        while 60.0 / period >= BPM_RANGE[1]:
            period *= 2
    out = [b[0]]
    for t in b[1:]:
        iv = t - out[-1]
        k = int(round(iv / period))
        if k < 1:
            continue
        out += list(out[-1] + iv * np.arange(1, k) / k) + [t]
    return np.array(out)


def grid(beats: np.ndarray, downbeats: np.ndarray | None, bpb: int = 4, fix: bool = False) -> np.ndarray:
    """Start the grid on the beat phase that most downbeats agree with; extend one bar back if it starts late."""
    beats = fix_beats(beats) if fix else np.asarray(beats, float)
    if downbeats is not None and len(downbeats):
        votes = np.zeros(bpb)
        for d in downbeats:
            votes[int(np.argmin(np.abs(beats - d))) % bpb] += 1
        beats = beats[int(np.argmax(votes)):]
    if len(beats) > 1 and beats[0] > 0:
        per = float(np.median(np.diff(beats[:9])))
        beats = np.concatenate([beats[0] - per * np.arange(bpb, 0, -1), beats])
    return beats


_PM2S, _BT = {}, {}


def pm2s_beats(mid_path: str):
    """PM2S joint beat / downbeat RNN on a performance MIDI. Needs PM2S cloned at $PM2S_DIR (default ~/ext/PM2S)."""
    if not _PM2S:
        d = os.environ.get("PM2S_DIR", os.path.expanduser("~/ext/PM2S"))
        if d not in sys.path:
            sys.path.insert(0, d)
        from pm2s.features.beat import RNNJointBeatProcessor
        _PM2S["p"] = RNNJointBeatProcessor()
    out = _PM2S["p"].process(mid_path)
    return (np.asarray(out[0]), np.asarray(out[1])) if isinstance(out, tuple) else (np.asarray(out), None)


def beatthis_beats(wav_path: str, device: str = "cpu"):
    """beat_this (checkpoint final0, no DBN) on an audio file -> (beats, downbeats) in seconds."""
    if not _BT:
        from beat_this.inference import File2Beats
        _BT["f"] = File2Beats(checkpoint_path="final0", device=device, dbn=False)
    b, d = _BT["f"](wav_path)
    return np.asarray(b), np.asarray(d)


def nom_fit(pm: pretty_midi.PrettyMIDI) -> float:
    """Share of onsets within NOM_TOL beat of the file's own 16th grid (its tempo map). 1 = played to a click."""
    on = np.array([n.start for i in pm.instruments if not i.is_drum for n in i.notes])
    if len(on) == 0:
        return 1.0
    bt = pm.get_beats()
    if len(bt) < 2:
        return 1.0
    per = bt[-1] - bt[-2]
    bt = np.concatenate([bt, bt[-1] + per * np.arange(1, int((on.max() - bt[-1]) / per) + 3)])
    q = np.interp(on, bt, np.arange(len(bt), dtype=float))
    return round(float(np.mean(np.abs(q * 4 - np.round(q * 4)) / 4 < NOM_TOL)), 4)


def midi_score(path: str, mode: str = "auto"):
    """MIDI file -> (PianoScore, info). mode: auto (detector), nominal (file tempo, the old behaviour), pm2s."""
    from .e2e import score_from_midi_seconds
    from .pop909 import parse_pop909
    pm = pretty_midi.PrettyMIDI(path)
    info = {"kind": "midi", "nom_fit": nom_fit(pm), "nom_tau": NOM_TAU}
    use = mode if mode != "auto" else ("nominal" if info["nom_fit"] >= NOM_TAU else "pm2s")
    if use == "pm2s":
        try:
            b, d = pm2s_beats(path)
            ps = score_from_midi_seconds(pm, grid(b, d, fix=True))
            info.update(frontend="pm2s_fix", tempo=round(ps.tempo, 1))
            return ps, info
        except ImportError as e:
            info["frontend_fallback"] = f"PM2S unavailable ({e}); file tempo used"
    info["frontend"] = "nominal"
    return parse_pop909(path), info


def audio_grid(wav_path: str, device: str = "cpu"):
    """Audio file -> beat grid in seconds with beat_this + fix_beats, or None if beat_this is not installed."""
    try:
        b, d = beatthis_beats(wav_path, device)
    except ImportError:
        return None
    return grid(b, d, fix=True)
