"""End-to-end pipeline with stand-ins for a guitarist and a listener.

    piano audio (wav/mp3/...) --Basic Pitch transcription + beat tracking--> PianoScore
    piano MIDI ---------------------------------------------------------------^
    PianoScore --arranger (mlp8k8 by default)--> guitar tab --FluidSynth--> guitar audio

Automatic checks (nobody here plays guitar):
  guitar_checks  "virtual guitarist": the Viterbi fingering of the stitched tab (left-hand physics calibrated on GAPS):
                 share of playable time points, stretch, hand speed, barre use, neck position, our difficulty D and the
                 difficulty measures of other papers (Song2Guitar a_move / a_string, Fretting-Transformer).
  audio_checks   "virtual listener": an independent transcription model (Basic Pitch) listens to the piano audio and to
                 the rendered guitar audio; reports chroma similarity of the two recordings and how much of the piano's
                 top line (tune) is heard in the guitar's top line (pitch class, onset within 100 ms).
  content_scores against POP909 human annotations (melody track, chord labels), on the original beat grid, with an
                 onset tolerance so transcribed inputs are scored the same way as clean MIDI.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pretty_midi

from .content import Content, beat_grid, chord_of, extract, skyline
from .score import Bar, PianoScore, PNote, snap

HERE = os.path.dirname(os.path.abspath(__file__))
SF2_CANDIDATES = [os.environ.get("P2G_SF2", ""), os.path.join(HERE, "../../assets_sf/MuseScore_General.sf3"),
                  os.path.join(HERE, "../assets/MuseScore_General.sf3"),
                  os.path.join(os.path.dirname(pretty_midi.__file__), "TimGM6mb.sf2")]
AUDIO_EXT = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aiff", ".aif")


def default_sf2() -> str:
    for p in SF2_CANDIDATES:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError("no soundfont found; set P2G_SF2")


def device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------------------------- audio I/O

def render(midi_path: str, wav_path: str, sf2: str | None = None, gain: float = 0.7, rate: int = 44100,
           program: int | None = None) -> str:
    """MIDI -> WAV with FluidSynth. program: force every non-drum track to this GM program (0 piano, 24 nylon,
    25 steel)."""
    if not shutil.which("fluidsynth"):
        raise RuntimeError("fluidsynth not found (brew install fluid-synth / apt install fluidsynth)")
    src = midi_path
    if program is not None:
        pm = pretty_midi.PrettyMIDI(midi_path)
        for inst in pm.instruments:
            if not inst.is_drum:
                inst.program = program
        src = tempfile.mktemp(suffix=".mid")
        pm.write(src)
    subprocess.run(["fluidsynth", "-ni", "-g", str(gain), "-r", str(rate), "-F", wav_path, sf2 or default_sf2(), src],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return wav_path


def to_mp3(wav_path: str, mp3_path: str, start: float = 0.0, dur: float | None = None, fade: float = 0.5,
           loudnorm: bool = True) -> str:
    """Cut, fade and loudness-normalise (EBU R128, -20 LUFS) so no system wins a listening test by being louder."""
    af = []
    if loudnorm:
        af.append("loudnorm=I=-20:TP=-2:LRA=11")
    if dur:
        af.append(f"afade=t=in:st=0:d={fade}")
        af.append(f"afade=t=out:st={max(dur - fade, 0)}:d={fade}")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", wav_path]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-af", ",".join(af), "-ac", "2", "-ar", "44100", "-b:a", "160k", mp3_path]
    subprocess.run(cmd, check=True)
    return mp3_path


_KONG = None


def _apply_sustain(inst) -> None:
    """kong_pedal (12-16): Kong's notes end at key release and the sustain pedal comes as CC64, while Basic Pitch (and the
    ear) report how long a note sounds. With pedal-down held notes cut short, chord recognition loses chroma (Kong e2e:
    MA +.04 but CA -.04). Extend each note whose release falls inside a pedal-down span to the pedal release, but never
    past the next onset of the same pitch."""
    cc = sorted((c.time, c.value >= 64) for c in inst.control_changes if c.number == 64)
    spans, down = [], None
    for t, on in cc:
        if on and down is None:
            down = t
        elif not on and down is not None:
            spans.append((down, t))
            down = None
    if down is not None:
        spans.append((down, max([n.end for n in inst.notes] + [down])))
    if not spans:
        return
    by_pitch: dict = {}
    for n in sorted(inst.notes, key=lambda n: n.start):
        by_pitch.setdefault(n.pitch, []).append(n)
    for ns in by_pitch.values():
        for i, n in enumerate(ns):
            for a, b in spans:
                if a <= n.end < b:
                    nxt = ns[i + 1].start if i + 1 < len(ns) else b
                    n.end = max(n.end, min(b, nxt))
                    break


def transcribe(audio_path: str, method: str | None = None) -> pretty_midi.PrettyMIDI:
    """Polyphonic audio -> MIDI.
    method (default env P2G_TRANSCRIBER, else "basic_pitch"):
      basic_pitch : Spotify's Basic Pitch (ICASSP 2022; Apache-2.0), instrument-agnostic.
      kong_pedal  : kong with note ends extended by the sustain pedal (audible duration, like Basic Pitch).
      kong        : piano-specific high-resolution CRNN of Kong et al. (TASLP 2021; MIT, `piano_transcription_inference`,
                    checkpoint from Zenodo 4034264 loaded with torch weights_only=True). 12-15 test: does a piano
                    transcriber close the MIDI -> audio gap (MA .79 -> .59)?"""
    import warnings
    warnings.filterwarnings("ignore")
    method = method or os.environ.get("P2G_TRANSCRIBER", "basic_pitch")
    if method in ("kong", "kong_pedal"):
        global _KONG
        import tempfile
        import torch
        import librosa
        from piano_transcription_inference import PianoTranscription, sample_rate
        if _KONG is None:
            _KONG = PianoTranscription(device="cuda" if torch.cuda.is_available() else "cpu")
            if os.environ.get("P2G_KONG_ONSET"):  # default 0.3; lower -> more (quiet) notes
                _KONG.onset_threshold = float(os.environ["P2G_KONG_ONSET"])
        audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
        with tempfile.TemporaryDirectory() as td:
            mid = os.path.join(td, "kong.mid")
            _KONG.transcribe(audio, mid)
            pm = pretty_midi.PrettyMIDI(mid)
        for inst in pm.instruments:
            if method == "kong_pedal":
                _apply_sustain(inst)
            inst.control_changes = []  # notes only
        return pm
    from basic_pitch.inference import predict
    _, pm, _ = predict(audio_path)
    return pm


def track_beats(audio_path: str) -> np.ndarray:
    import librosa
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    _, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    return librosa.frames_to_time(frames, sr=sr)


def refine_beats(bt: np.ndarray, pm: pretty_midi.PrettyMIDI, beats_per_bar: int = 4) -> tuple[np.ndarray, dict]:
    """Fix the two errors of a plain beat tracker on piano audio (diagnosed on POP909 renders, 12-13):
    (1) phase: a constant lag (~47 ms) and sometimes off-beat locking -> shift the grid by the circular mean of the
        transcribed onsets' beat phase (bass and loud notes weigh more; they sit on beats);
    (2) bar phase: the first tracked beat is taken as a downbeat, right for only ~1/4 of songs -> pick the beat-of-bar
        phase that maximises bass onsets + harmonic change (beat-synchronous chroma novelty) on downbeats.
    Also extends the grid back to t <= 0 so that pickup notes are kept. Returns (beats, info)."""
    bt = np.asarray(bt, float)
    period = float(np.median(np.diff(bt)))
    notes = [n for i in pm.instruments if not i.is_drum for n in i.notes]
    if len(notes) < 8 or len(bt) < 8:
        return bt, {"shift_ms": 0.0, "bar_phase": 0}
    ext = np.concatenate([bt[0] - period * np.arange(64, 0, -1), bt, bt[-1] + period * np.arange(1, 65)])
    idx = np.arange(len(ext), dtype=float)
    t = np.array([n.start for n in notes])
    w = np.array([n.velocity / 127.0 * (2.0 if n.pitch < 55 else 1.0) for n in notes])
    q = np.interp(t, ext, idx)
    z = np.sum(w * np.exp(2j * np.pi * (q - np.round(q))))
    shift = float(np.angle(z) / (2 * np.pi)) * period  # seconds; onsets sit `shift` after the beats
    bt = bt + shift
    # back-extend to t <= 0
    nb = int(np.ceil(max(bt[0], 0.0) / period)) + 1
    bt = np.concatenate([bt[0] - period * np.arange(nb, 0, -1), bt])
    ext = np.concatenate([bt, bt[-1] + period * np.arange(1, 65)])
    idx = np.arange(len(ext), dtype=float)
    q = np.interp(t, ext, idx)
    nbeat = len(ext)
    bass = np.zeros(nbeat)
    chroma = np.zeros((nbeat, 12))
    for n, qq in zip(notes, q):
        b = int(np.round(qq)) if abs(qq - np.round(qq)) < 0.2 else None
        if b is not None and 0 <= b < nbeat and n.pitch < 55:
            bass[b] += n.velocity / 127.0
        k = int(np.floor(qq))
        if 0 <= k < nbeat:
            chroma[k, n.pitch % 12] += (n.end - n.start) * n.velocity / 127.0
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9
    nov = np.r_[0.0, 1.0 - np.sum(chroma[1:] * chroma[:-1], axis=1)]
    nov[np.linalg.norm(chroma, axis=1) < 0.5] = 0.0
    sc = [float(bass[p::beats_per_bar].sum() / (bass.sum() + 1e-9) + nov[p::beats_per_bar].sum() / (nov.sum() + 1e-9))
          for p in range(beats_per_bar)]
    p = int(np.argmax(sc))
    bt = bt[p:] if p else bt
    if bt[0] > 0:  # keep t <= 0 covered with whole bars
        bt = np.concatenate([bt[0] - period * np.arange(beats_per_bar, 0, -1), bt])
    return bt, {"shift_ms": round(shift * 1000, 1), "bar_phase": p, "phase_scores": [round(x, 3) for x in sc]}


def smooth_beats(bt: np.ndarray, w: int = 8) -> np.ndarray:
    """Local linear fit of beat times over +-w beats. librosa's tracker places beats on 23-ms frames, so a steady
    100-BPM song comes out as a 25/26-frame zigzag (+-12 ms); with GRID = 12 (50 ms per slot at 100 BPM) that pushes
    onsets near a slot boundary into the neighbouring slot (16ths read as triplets). The fit keeps slow tempo changes
    (w = 8 is two 4/4 bars each side). On the 30-song e2e set it recovers MA +.022 +- .005 and CA +.026 +- .009 of
    the .038 MA lost to tracked beats (12-14)."""
    bt = np.asarray(bt, float)
    i = np.arange(len(bt), dtype=float)
    out = np.empty_like(bt)
    for k in range(len(bt)):
        a, b = max(0, k - w), min(len(bt), k + w + 1)
        out[k] = np.polyval(np.polyfit(i[a:b], bt[a:b], 1), i[k])
    return out


def chord_bar_phase(pm: pretty_midi.PrettyMIDI, bt: np.ndarray, cx, how: str = "change",
                    beats_per_bar: int = 4, prior: list | None = None, w_prior: float = 0.5) -> tuple[np.ndarray, dict]:
    """Re-pick the bar phase (which tracked beat is a downbeat) with the learned chord recogniser. Its input includes
    the beat-in-bar position, and it was trained on POP909 where chords change on bar lines, so the right phase
    gives (conf) more confident per-beat chord posteriors and (change) chord changes that fall on downbeats.
    bt: a grid whose index 0 is the current downbeat guess. Returns (grid, info)."""
    from .chord_model import beat_features, beat_positions, song_logprobs, viterbi
    from .content import beat_grid
    bt = np.asarray(bt, float)
    period = float(np.median(np.diff(bt)))
    sc = []
    for p in range(beats_per_bar):
        g = bt[p:]
        if g[0] > 0:
            g = np.concatenate([g[0] - period * np.arange(beats_per_bar, 0, -1), g])
        ps = score_from_midi_seconds(pm, g)
        beats = beat_grid(ps.bars)
        F, bpos = beat_features(ps.notes, beats), beat_positions(ps.bars)
        lp = song_logprobs(cx.model, F, bpos[:len(F)], cx.device)
        if how == "conf":
            sc.append(float(lp.max(1).mean()))
        else:
            path = viterbi(lp, cx.tau)
            ch = np.nonzero(path[1:] != path[:-1])[0] + 1
            sc.append(float(np.mean(ch % beats_per_bar == 0)) if len(ch) else 0.0)
    if prior is not None:  # 'mix': add refine's own phase scores (bass on downbeats + harmonic change), rotated so
        # that prior[0] belongs to the current downbeat guess, normalised to [0, 1]
        pr = np.asarray(prior, float)
        pr = pr / (pr.max() + 1e-9)
        sc = [x + w_prior * pr[q] for q, x in enumerate(sc)]
    p = int(np.argmax(sc))
    g = bt[p:]
    if g[0] > 0:
        g = np.concatenate([g[0] - period * np.arange(beats_per_bar, 0, -1), g])
    return g, {"chord_phase": p, "chord_phase_scores": [round(x, 4) for x in sc]}


def score_from_midi_seconds(pm: pretty_midi.PrettyMIDI, beat_times: np.ndarray, beats_per_bar: int = 4) -> PianoScore:
    """Notes in seconds + a beat grid in seconds -> PianoScore in quarter notes (one beat = one quarter), 4/4 bars
    starting at the first beat. Notes before the first beat are dropped."""
    bt = np.asarray(beat_times, float)
    if len(bt) < 2:
        raise ValueError("beat tracking found fewer than 2 beats")
    period = float(np.median(np.diff(bt)))
    # extend the grid linearly so notes after the last tracked beat still map
    n_ext = 64
    bt = np.concatenate([bt, bt[-1] + period * np.arange(1, n_ext + 1)])
    idx = np.arange(len(bt), dtype=float)

    def q(t):
        return float(np.interp(t, bt, idx))

    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if n.start < bt[0] - 0.05:
                continue
            on = snap(max(q(n.start), 0.0))
            off = snap(q(n.end))
            notes.append(PNote(on, max(off - on, 1 / 12), n.pitch))
    notes.sort(key=lambda n: (n.onset, n.pitch))
    if not notes:
        raise ValueError("no notes transcribed")
    end = max(n.onset + n.dur for n in notes)
    nbar = int(np.ceil(end / beats_per_bar))
    bars = [Bar(i * float(beats_per_bar), float(beats_per_bar), beats_per_bar, 4) for i in range(nbar)]
    return PianoScore(notes, bars, 60.0 / period, meta={"beat_times": beat_times.tolist()})


def load_input(path: str, beats: str = "track", tempo: float | None = None, cache_dir: str | None = None,
               chord_ckpt: str | None = None, midi_front: str = "nominal"):
    """MIDI -> midi_front: 'nominal' (file tempo), 'pm2s', 'auto' (nom_fit detector, p2g/frontend.py).
    Audio -> Basic Pitch + beats ('track' = librosa beat tracker; 'beatthis_fix' = beat_this + fix_beats, the
    unsteady-input front end of p2g/frontend.py, falls back to track_refine_smooth if beat_this is missing;
    'oracle' = constant tempo starting at t = 0, for audio rendered from a known MIDI). Returns (PianoScore, info)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mid", ".midi"):
        from .frontend import midi_score
        return midi_score(path, midi_front)
    if ext not in AUDIO_EXT:
        raise ValueError(f"unsupported input {ext}")
    pm = transcribe(path)
    if cache_dir:
        pm.write(os.path.join(cache_dir, "transcription.mid"))
    if beats in ("oracle", "oracle_pad1"):
        if not tempo:
            raise ValueError("oracle beats need --tempo")
        dur = pm.get_end_time()
        bt = np.arange(0, dur + 60.0 / tempo, 60.0 / tempo)
        if beats == "oracle_pad1":  # diagnostic: same grid with one empty bar in front (bar numbering shifted by 1)
            bt = np.concatenate([-60.0 / tempo * np.arange(4, 0, -1), bt])
        extra = {}
    elif beats == "beatthis_fix":
        from .frontend import audio_grid
        wav = path
        if ext != ".wav":
            wav = os.path.join(cache_dir or tempfile.mkdtemp(), "beat_input.wav")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", wav], check=True)
        bt = audio_grid(wav, device())
        extra = {"frontend": "beatthis_fix"}
        if bt is None:
            bt, extra = refine_beats(track_beats(path), pm)
            bt = smooth_beats(bt, 8)
            extra.update(frontend="track_refine_smooth", frontend_fallback="beat_this unavailable")
    elif beats == "oracle_refine":  # diagnostic: perfect grid, then refine's phase shift + bar-phase choice
        bt, extra = refine_beats(np.arange(0, pm.get_end_time() + 60.0 / tempo, 60.0 / tempo), pm)
    else:
        bt = track_beats(path)
        extra = {}
        if beats in ("track_refine", "track_refine_trim"):
            bt, extra = refine_beats(bt, pm)
        if beats.startswith("track_refine_smooth") and "_cc" not in beats:  # refine (phase, bar phase), then remove the beat jitter
            bt, extra = refine_beats(bt, pm)
            bt = smooth_beats(bt, int(beats[len("track_refine_smooth"):] or 8))
        if beats in ("track_refine_smooth_cc", "track_refine_smooth_ccmix"):
            # deployed grid + bar phase re-picked by the learned chord recogniser (chord changes on downbeats)
            bt, extra = refine_beats(bt, pm)
            bt = smooth_beats(bt, 8)
            from .chord_model import ChordExtractor
            p0 = extra.get("bar_phase", 0)
            prior = None
            if beats.endswith("mix") and extra.get("phase_scores"):
                prior = [extra["phase_scores"][(p0 + q) % 4] for q in range(4)]
            bt, e2 = chord_bar_phase(pm, bt, ChordExtractor(chord_ckpt, device=device()), "change", prior=prior)
            extra.update(e2)
        if beats == "track_refine_trim":  # drop whole leading bars that end before the first transcribed onset
            first = min((n.start for i in pm.instruments if not i.is_drum for n in i.notes), default=0.0)
            k = 0
            while len(bt) > k + 8 and bt[k + 4] <= first - 0.05:
                k += 4
            bt = bt[k:]
            extra["trim_bars"] = k // 4
    ps = score_from_midi_seconds(pm, bt)
    return ps, {"kind": "audio", "beats": beats, "tempo": ps.tempo, "n_notes": len(ps.notes), **extra}


def seconds_of(ps: PianoScore, info: dict):
    """quarter position in ps -> seconds (constant tempo for MIDI / oracle beats, the tracked grid otherwise)."""
    bt = (ps.meta or {}).get("beat_times")
    if bt:
        bt = np.asarray(bt, float)
        period = float(np.median(np.diff(bt)))
        bt = np.concatenate([bt, bt[-1] + period * np.arange(1, 65)])
        return lambda q: float(np.interp(q, np.arange(len(bt), dtype=float), bt))
    spq = 60.0 / ps.tempo
    return lambda q: q * spq


# ----------------------------------------------------------------------------------------------- arranging

_MODEL = {}


def get_model(ckpt: str):
    from .runner import load_model, pool
    pool()  # fork the scoring pool before the model touches MPS / CUDA
    if ckpt not in _MODEL:
        _MODEL[ckpt] = load_model(ckpt, device=device())[0]
    return _MODEL[ckpt]


def arrange_score(ps: PianoScore, ckpt: str = "runs/mlp8k8/best.pt", cond: dict | None = None, G: int = 4,
                  lock: bool = False, chord_ckpt: str | None = None, melody_ckpt: str | None = None, melody_thr: float | None = None,
                  ctx: bool = True, join_w: float = 1.0, oct_w: float = 0.5, beam: int = 1, lis: dict | None = None,
                  reduce: str | None = None):
    """Whole-song arrangement (same procedure as scripts/arrange.py). Returns (tab, segs, picks, report).
    reduce: p2g/reduce.py level applied to the piano before extraction (the reported scores are then vs the
    reduced content; score against the original separately)."""
    from .arrange import arrange_songs, segments_of, song_report, stitch
    from .tokenizer import Tokenizer
    tok = Tokenizer()
    model = get_model(ckpt)
    if reduce and reduce != "none":
        from .reduce import reduce_notes
        ps = PianoScore(reduce_notes(ps.notes, reduce, ps.bars), ps.bars, ps.tempo, ps.chords, ps.melody_track, ps.meta)
    segs = segments_of(ps)
    if melody_ckpt:
        from .melody_model import MelodyExtractor
        mx = MelodyExtractor(melody_ckpt, device=device())
        if melody_thr is not None:
            mx.thr = melody_thr
        mel = mx([(s["notes"], s["bars"]) for s in segs])
        for s, m in zip(segs, mel):
            s["content"] = extract(s["notes"], s["bars"], melody=m)
    if chord_ckpt:
        from .chord_model import ChordExtractor
        cx = ChordExtractor(chord_ckpt, device=device())
        ch = dict(zip([round(b[0], 4) for b in beat_grid(ps.bars)], cx(ps.notes, ps.bars)))
        for s in segs:
            c = s["content"]
            lc = [ch.get(round(b0 + s["start"], 4), c0) for (b0, _), c0 in zip(c.beats, c.chords)]
            s["content"] = Content(c.melody, c.beats, lc, c.bars, c.bass)
    picks = arrange_songs(model, tok, [segs], cond or {}, G=G, fix_capo=True, ctx=ctx, join_w=join_w, oct_w=oct_w,
                          lock=lock, beam=beam, lis=lis)[0]
    tab, _ = stitch(segs, picks, ps.tempo)
    rep = song_report(segs, picks, ps.tempo)
    return tab, segs, picks, rep


def write_tab_midi(tab, path: str, sec, program: int = 24, velocity: int = 80):
    """Stitched tab -> MIDI in real time (sec: quarter -> seconds, so tracked tempo changes are kept)."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tab.tempo)
    inst = pretty_midi.Instrument(program=program, name="Guitar")
    for n in tab.notes:
        s, e = sec(n.onset), sec(n.onset + max(n.dur, 1 / 12))
        inst.notes.append(pretty_midi.Note(velocity=velocity, pitch=int(n.pitch), start=s, end=max(e, s + 0.03)))
    pm.instruments.append(inst)
    pm.write(path)
    return path


def ascii_tab(tab, bars_per_line: int = 4, cols_per_q: int = 4) -> str:
    """Plain-text tablature (string 1 = high E on top), 16th-note columns."""
    names = ["e", "B", "G", "D", "A", "E"]
    lines = []
    for b0 in range(0, len(tab.bars), bars_per_line):
        bs = tab.bars[b0:b0 + bars_per_line]
        rows = {s: [] for s in range(1, 7)}
        for b in bs:
            ncol = int(round(b.length * cols_per_q))
            cells = {s: ["-"] * ncol for s in range(1, 7)}
            for n in tab.notes:
                if b.start - 1e-6 <= n.onset < b.start + b.length - 1e-6:
                    c = min(int(round((n.onset - b.start) * cols_per_q)), ncol - 1)
                    cells[n.string][c] = str(n.fret)
            for s in range(1, 7):
                rows[s].append("".join(x if len(x) == 1 else x for x in cells[s]))
        for s in range(1, 7):
            lines.append(names[s - 1] + "|" + "|".join(rows[s]) + "|")
        lines.append("")
    head = f"capo {tab.capo}" if tab.capo else "no capo"
    return head + "\n" + "\n".join(lines)


# ----------------------------------------------------------------------------------------------- checks

def guitar_checks(tab) -> dict:
    """Virtual guitarist: can a hand with GAPS-calibrated reach and speed play it, and how hard is it?"""
    from .rewards.fingering import default_profile, difficulty, viterbi
    from .rewards.style import diff_measures
    hp = default_profile()
    if not tab.notes:
        return {"playable_share": 0.0}
    fr = viterbi(tab, hp)
    spans = np.array(fr.spans or [0.0])
    speeds = np.array(fr.speeds or [0.0])
    dm = diff_measures(tab)
    D = difficulty(fr, hp)
    level = "beg" if D < 0.5419 else ("int" if D < 0.8312 else "adv")
    frets = [n.fret + tab.capo for n in tab.notes if n.fret > 0]
    out = {"playable_share": round(fr.feasible_rate, 4),
           "max_stretch_mm": round(float(spans.max()), 1), "p95_stretch_mm": round(float(np.quantile(spans, .95)), 1),
           "comfortable_stretch_mm": round(hp.s_comf, 1), "max_stretch_limit_mm": round(hp.s_max, 1),
           "p95_hand_speed_mm_s": round(float(np.quantile(speeds, .95)), 1), "free_speed_mm_s": round(hp.v_free, 1),
           "barre_share": round(float(np.mean(fr.barres)) if fr.barres else 0.0, 3),
           "mean_fret": round(float(np.mean(frets)) if frets else 0.0, 2), "max_fret": int(max(frets) if frets else 0),
           "open_string_share": round(float(np.mean([n.fret == 0 for n in tab.notes])), 3),
           "D": round(float(D), 3), "level_by_D": level,
           "a_move": round(dm["a_move"], 3), "a_string": round(dm["a_string"], 3), "ft_diff": round(dm["ft_diff"], 3),
           "notes_per_quarter": round(dm["density"], 3), "n_notes": len(tab.notes)}
    out["verdict"] = ("playable" if out["playable_share"] >= 0.99 else
                      "mostly playable" if out["playable_share"] >= 0.95 else "has unplayable spots")
    return out


def _topline_sec(pm: pretty_midi.PrettyMIDI):
    notes = [PNote(n.start, n.end - n.start, n.pitch) for i in pm.instruments if not i.is_drum for n in i.notes]
    notes.sort(key=lambda n: (n.onset, n.pitch))
    # cluster onsets within 50 ms, keep the highest (a skyline on real time)
    out, last = [], None
    for n in sorted(notes, key=lambda n: (n.onset, -n.pitch)):
        if last is not None and n.onset - last.onset < 0.05:
            continue
        out.append(n)
        last = n
    return out


def tol_f1(ref, out, tol: float, octave_free: bool = True):
    """Note F1: same pitch class (or pitch) and onset within tol, one-to-one greedy, best of 12 transpositions."""
    if not ref or not out:
        return 0.0
    best = 0.0
    ro = np.array([r.onset for r in ref])
    for t in range(12):
        used = np.zeros(len(ref), bool)
        tp = 0
        for o in out:
            pc = (o.pitch - t) % 12 if octave_free else o.pitch - t
            cand = np.where((np.abs(ro - o.onset) <= tol) & ~used)[0]
            for i in cand:
                rp = ref[i].pitch % 12 if octave_free else ref[i].pitch
                if rp == pc:
                    used[i] = True
                    tp += 1
                    break
        if tp:
            p, r = tp / len(out), tp / len(ref)
            best = max(best, 2 * p * r / (p + r))
    return float(best)


def audio_checks(piano_wav: str, guitar_wav: str, piano_pm: pretty_midi.PrettyMIDI | None = None,
                 guitar_pm: pretty_midi.PrettyMIDI | None = None) -> dict:
    """Virtual listener: independent model (Basic Pitch) + chroma, on the two recordings."""
    import librosa
    y1, sr = librosa.load(piano_wav, sr=22050, mono=True)
    y2, _ = librosa.load(guitar_wav, sr=22050, mono=True)
    n = min(len(y1), len(y2))
    c1 = librosa.feature.chroma_cqt(y=y1[:n], sr=sr, hop_length=2048)
    c2 = librosa.feature.chroma_cqt(y=y2[:n], sr=sr, hop_length=2048)
    m = min(c1.shape[1], c2.shape[1])
    c1, c2 = c1[:, :m], c2[:, :m]
    cos = (c1 * c2).sum(0) / (np.linalg.norm(c1, axis=0) * np.linalg.norm(c2, axis=0) + 1e-9)
    # chance level: chroma of the guitar against the piano shifted by 4 s (same key, different moment)
    sh = max(1, int(4 * sr / 2048))
    base = ((c1[:, sh:] * c2[:, :-sh]).sum(0) / (np.linalg.norm(c1[:, sh:], axis=0) * np.linalg.norm(c2[:, :-sh], axis=0)
                                                + 1e-9)) if m > sh + 1 else np.array([np.nan])
    piano_pm = piano_pm or transcribe(piano_wav)
    guitar_pm = guitar_pm or transcribe(guitar_wav)
    tl_p, tl_g = _topline_sec(piano_pm), _topline_sec(guitar_pm)
    return {"chroma_cos": round(float(np.mean(cos)), 3), "chroma_cos_shifted4s": round(float(np.nanmean(base)), 3),
            "tune_heard_F1": round(tol_f1(tl_p, tl_g, 0.10), 3),
            "pitch_classes_heard_F1": round(tol_f1([PNote(n.start, 0, n.pitch) for i in piano_pm.instruments
                                                    for n in i.notes],
                                                   [PNote(n.start, 0, n.pitch) for i in guitar_pm.instruments
                                                    for n in i.notes], 0.10), 3)}


def content_scores(ref: PianoScore, out_notes_q_ref: list[PNote], tol_q: float = 0.125) -> dict:
    """Score output notes (already on ref's quarter grid) against ref's human melody track and chord labels per
    4-bar window, like scripts/oracle_content.py but onset-tolerant. Returns MA_h, CA_h (and against E of ref)."""
    from .data import window_notes
    from .evaluate import chord_accuracy
    from .content import chord_index
    from bisect import bisect_right

    def gt(t):
        i = bisect_right([c[0] for c in ref.chords], t + 1e-6) - 1
        if i < 0 or ref.chords[i][1] is None:
            return 0
        return chord_index(ref.chords[i][1], ref.chords[i][2])

    snapped = [PNote(round(n.onset * 4) / 4, n.dur, n.pitch) for n in out_notes_q_ref]  # 16th grid
    ma, ca, ma_e, ca_e = [], [], [], []
    for i0 in range(0, len(ref.bars) - 3, 4):
        bars = [Bar(b.start - ref.bars[i0].start, b.length, b.num, b.den) for b in ref.bars[i0:i0 + 4]]
        src = window_notes(ref.notes, ref.bars, i0, i0 + 4)
        out = window_notes(snapped, ref.bars, i0, i0 + 4)
        if len(src) < 4:
            continue
        E = extract(src, bars)
        oc = extract(out, bars) if out else None
        hm = window_notes(ref.melody_track, ref.bars, i0, i0 + 4) if ref.melody_track else []
        hm = sorted({m.onset: m for m in sorted(hm, key=lambda m: -m.pitch)}.values(), key=lambda m: m.onset)
        if oc is None:
            ma.append(0.0); ca.append(0.0); ma_e.append(0.0); ca_e.append(0.0)  # noqa: E702
            continue
        if len(hm) >= 4:
            ma.append(tol_f1(hm, oc.melody, tol_q))
        ma_e.append(tol_f1(E.melody, oc.melody, tol_q))
        if ref.chords:
            H = Content(hm, E.beats, [gt(s + ref.bars[i0].start) for s, _ in E.beats], E.bars, E.bass)
            if any(H.chords):
                ca.append(max(chord_accuracy(H, oc, t) for t in range(12)))
        ca_e.append(max(chord_accuracy(E, oc, t) for t in range(12)))
    f = lambda v: round(float(np.mean(v)), 4) if v else None  # noqa: E731
    return {"MA_h": f(ma), "CA_h": f(ca), "MA_E": f(ma_e), "CA_E": f(ca_e), "windows": len(ma_e)}


def listener_song(ref: PianoScore, out_q: list[PNote]) -> dict:
    """Song-level listener features on the reference quarter grid (see arrange.listener_terms):
    top = share of reference melody notes played as the highest output note (pitch class, 1/8-beat tolerance),
    sync = share of output onsets within 1/8 beat of a source onset, npq = output notes per quarter."""
    if not out_q:
        return {"lis_top": 0.0, "lis_sync": 0.0, "lis_npq": 0.0}
    tol = 0.125
    on = np.array(sorted({round(n.onset, 3) for n in out_q}))
    hi = {}
    for n in out_q:
        k = round(n.onset, 3)
        hi[k] = max(hi.get(k, -1), n.pitch)
    keys = np.array(sorted(hi))
    top = 0
    for m in ref.melody_track:
        j = int(np.argmin(np.abs(keys - m.onset)))
        top += abs(keys[j] - m.onset) <= tol and hi[keys[j]] % 12 == m.pitch % 12
    src = np.array(sorted({n.onset for n in ref.notes}))
    sync = float(np.mean([np.min(np.abs(src - x)) <= tol for x in on])) if len(src) else 0.0
    length = sum(b.length for b in ref.bars) or 1.0
    return {"lis_top": top / max(1, len(ref.melody_track)), "lis_sync": sync, "lis_npq": len(out_q) / length}


def notes_to_ref_grid(tab_notes, sec, ref: PianoScore) -> list[PNote]:
    """Output tab notes (input grid) -> seconds -> the reference (clean MIDI) quarter grid."""
    spq = 60.0 / ref.tempo
    return [PNote(sec(n.onset) / spq, max(sec(n.onset + n.dur) - sec(n.onset), 0.01) / spq, n.pitch) for n in tab_notes]


def chord_names(content: Content) -> list[str]:
    from .content import chord_name
    return [chord_name(c) if c else "N" for c in content.chords]


__all__ = ["render", "to_mp3", "transcribe", "track_beats", "load_input", "arrange_score", "guitar_checks",
           "audio_checks", "content_scores", "ascii_tab", "write_tab_midi", "seconds_of", "notes_to_ref_grid",
           "default_sf2", "device", "chord_of", "skyline", "refine_beats", "smooth_beats", "chord_bar_phase"]
