"""S_total = S_gate + 1[S_gate=1] * (sum_base w_k R_k + sum_task(c) w_k R_k)   (§6.5)."""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import editdistance
import numpy as np

from ..content import Content, chord_of, chord_tones, extract
from ..guitar import MAX_FRET
from ..musicxml_tab import tab_to_musicxml
from ..score import Tab
from ..tokenizer import Tokenizer, tab_pitch_notes
from .fingering import HandProfile, default_profile, difficulty, r_play, viterbi
from .harmony import r_harm, r_tex
from .idiom import r_idiom
from .style import r_style
from .melody import importance, melody_f1_cover, melody_f1_strict, r_mel

_CFG = os.path.join(os.path.dirname(__file__), "../../configs/physics.json")


@dataclass
class RewardConfig:
    w_base: dict = field(default_factory=lambda: {"mel": 1.0, "harm": 0.6, "play": 1.0, "tex": 0.4, "idiom": 0.2})
    w_task: dict = field(default_factory=lambda: {"rel": 1.0, "cont": 0.3, "rep": 0.3, "diff": 0.6, "hand": 0.8})
    compose: str = "sum"          # "sum" | "mult" (R_play as multiplicative gate on content rewards; RD7)
    floor: float = 0.6            # T1a reliability floor
    use_tex: bool = True          # RD6
    mel_transpose: bool = True    # RD5: enumeration oracle vs fixed key
    harm_align: bool = True       # RD4
    melody_mode: str = "monotonic"  # RD1: monotonic | positional | hungarian
    play_mode: str = "viterbi"      # RD2/RD3: viterbi | local | local_fret | hinge
    play_hinge: float = 0.9         # hinge mode: effort below the level that scores this under "viterbi" is free
    harm_mode: str = "weighted"     # RD4: weighted | binary
    # reward redesign v2 (aligning the rule rewards with what the listener/metric checks)
    mel_strict: float = 0.0       # blend weight of strict melody F1 (pitch class + exact onset) into R_mel
    mel_cover: bool = False       # strict F1 -> cover F1 (no penalty for accompaniment between melody notes)
    harm_chordrec: float = 0.0    # blend weight of chord recognisability (E(output) vs E(source), soft) into R_harm
    diff_center: bool = False     # T2: band-centred difficulty reward instead of flat in-band reward
    diff_mode: str = "band"       # T2: band (flat in-band, exp outside) | hybrid (band x in-band quantile shaping) | quantile (continuous target: the GAPS
                                  # quantile of D should hit cond["dq"] (sampled per prompt) or the level centre;
                                  # dense signal inside the band, Nakamura & Yoshii 2018 style continuous control)
    diff_qs: float = 0.1          # width of the quantile reward
    style: float = 0.0            # base weight of R_style (texture features inside the real-tab range)
    # T3 hand reward. effort: exp(-C/(T c0)) when feasible (every bit of extra ease is rewarded, so the group winner
    # is the sparsest arrangement even under a loose constraint). hinge: effort up to the level that scores
    # play_hinge is free (clipped constraint term, Pixel Reasoner eq. 10). ok: 1[feasible] only.
    hand_mode: str = "effort"


def tone_coverage(src: Content, out_notes, t: int) -> float:
    """Voicing fullness: mean over the source's chord segments of the share of its chord tones (root, 3rd, 5th, 7th;
    not extensions) sounding in the output during the segment, after transposition t. Unlike D it does not move
    when the same voicing is played higher on the neck."""
    parts = []
    for a, b, ch in src.segments():
        tones = {pc for pc, r in chord_tones(ch).items() if r != "ext"}
        if not tones:
            continue
        pcs = {(n.pitch - t) % 12 for n in out_notes if n.onset < b - 1e-6 and n.onset + n.dur > a + 1e-6}
        parts.append(len(tones & pcs) / len(tones))
    return float(np.mean(parts)) if parts else 0.0


def physics() -> dict:
    return json.load(open(_CFG)) if os.path.exists(_CFG) else {}


def hand_profile_from_cond(cond: dict) -> HandProfile:
    hp = default_profile()
    if cond.get("span", "any") != "any":
        hp.s_max = float(cond["span"])
        hp.s_comf = min(hp.s_comf, 0.7 * hp.s_max)
    if cond.get("barre", "any") == "no":
        hp.barre = False
    if cond.get("maxfret", "any") != "any":
        hp.max_fret = int(cond["maxfret"])
    return hp


def gate_check(tok: Tokenizer, gen_ids, content: Content, tuning, tempo):
    tab, err = tok.decode_tab(gen_ids, content.bars, tuning, tempo, MAX_FRET)
    if tab is None:
        return None, err
    if not tab.notes:
        return None, "empty"
    try:
        ET.fromstring(tab_to_musicxml(tab))
    except ET.ParseError:
        return None, "musicxml"
    return tab, None


def shape_string(tab: Tab) -> list[str]:
    g: dict[float, list] = {}
    for n in tab.notes:
        g.setdefault(n.onset, []).append((n.string, n.fret))
    return [",".join(f"{s}:{f}" for s, f in sorted(v)) for _, v in sorted(g.items())]


def binary_harmony(src: Content, out_c: Content, t: int) -> float:
    """Naive per-beat chord-label exact match (RD4 control)."""
    n = ok = 0
    for a, b in zip(src.chords, out_c.chords):
        if a:
            n += 1
            ra, qa = chord_of(a)
            rb, qb = chord_of(b)
            ok += rb is not None and (rb - t) % 12 == ra and qa == qb
    return ok / max(n, 1)


def chord_recognisability(src: Content, out_c: Content, t: int) -> float:
    """Soft per-beat agreement of chord labels E(output) vs E(source) under the melody transposition t:
    root .6 + quality .4. R_harm only checks pitch coverage; this checks that the result *sounds* like the chord."""
    n, ok = 0, 0.0
    for a, b in zip(src.chords, out_c.chords):
        if not a:
            continue
        n += 1
        ra, qa = chord_of(a)
        rb, qb = chord_of(b)
        if rb is not None and (rb - t) % 12 == ra:
            ok += 0.6 + 0.4 * (qa == qb)
    return ok / max(n, 1)


def melody_reward(cfg: RewardConfig, src: Content, out_c: Content):
    w = importance(src.melody, src.bars)
    ts = range(12) if cfg.mel_transpose else (0,)
    if cfg.melody_mode == "monotonic":
        return r_mel(src.melody, w, out_c.melody, ts)
    from .naive import r_mel_hungarian, r_mel_positional
    fn = r_mel_positional if cfg.melody_mode == "positional" else r_mel_hungarian
    return fn(src.melody, w, out_c.melody, ts)


def score_tab(tab: Tab, src: Content, cond: dict, cfg: RewardConfig = RewardConfig(), prev: dict | None = None,
              ref_tab: Tab | None = None) -> dict:
    """All reward components for a gate-passing tab. `prev` = {'tab','pos','src_last_pitch','out_last_pitch'}."""
    ph = physics()
    out_notes = tab_pitch_notes(tab)
    out_c = extract(out_notes, tab.bars)
    R = {}
    R["mel"], t = melody_reward(cfg, src, out_c)
    if cfg.harm_mode == "binary":
        R["harm"] = binary_harmony(src, out_c, t)
    else:
        R["harm"] = r_harm(src, out_notes, t, align=cfg.harm_align)
    if cfg.mel_strict > 0:
        R["mel_strict"], _ = (melody_f1_cover if cfg.mel_cover else melody_f1_strict)(src.melody, out_c.melody, t)
        R["mel"] = (1 - cfg.mel_strict) * R["mel"] + cfg.mel_strict * R["mel_strict"]
    if cfg.harm_chordrec > 0:
        R["chordrec"] = chord_recognisability(src, out_c, t)
        R["harm"] = (1 - cfg.harm_chordrec) * R["harm"] + cfg.harm_chordrec * R["chordrec"]
    fr = viterbi(tab)
    if cfg.play_mode == "viterbi":
        R["play"] = r_play(fr, ph.get("c0"))
    elif cfg.play_mode == "hinge":
        # effort as a constraint, not a target: no reward for being easier than a typical real tab (the p75 real-tab
        # effort maps to 1.0); only effort above the human range is penalised. Same physics, same scale c0.
        c0 = ph.get("c0", 0.1)
        x_ref = -np.log(cfg.play_hinge) * c0  # .9 = per-time-point cost of the p75 real tab (c0 is defined so)
        R["play"] = float(np.exp(-max(0.0, fr.cost / max(fr.T, 1) - x_ref) / c0)) if fr.T else 0.0
    else:
        from .naive import r_play_local
        R["play"] = r_play_local(tab, fret_count=cfg.play_mode == "local_fret")
    R["play_feasible"] = fr.feasible_rate
    beginner = cond.get("diff") == "beg"
    R["tex"] = r_tex(src, out_notes, t, per_bar=beginner) if cfg.use_tex else 1.0
    R["idiom"] = r_idiom(tab)
    if cfg.style > 0:
        R["style"] = r_style(tab)
    R["D"] = difficulty(fr)
    R["tc"] = tone_coverage(src, out_notes, t)
    R["t"] = t

    wb = dict(cfg.w_base)
    if cfg.style > 0:
        wb["style"] = cfg.style
    keys = [k for k in wb if cfg.use_tex or k != "tex"]
    if cfg.compose == "mult":
        content_keys = [k for k in keys if k != "play"]
        cw = sum(wb[k] for k in content_keys)
        base = sum(wb[k] * R[k] for k in content_keys) / cw * R["play"]
    else:
        base = sum(wb[k] * R[k] for k in keys) / sum(wb[k] for k in keys)
    R["base"] = base

    task = 0.0
    # T1a reliability: extra penalty below floor (risk-sensitive)
    R["rel"] = -max(0.0, cfg.floor - base)
    task += cfg.w_task["rel"] * R["rel"]
    # T1b continuity across segment boundary
    if prev is not None and prev.get("pos") is not None:
        fr_b = viterbi(tab, prev_pos=prev["pos"])
        boundary = max(0.0, fr_b.cost - fr.cost)
        oct_pen = 0.0
        if out_c.melody and prev.get("out_last_pitch") is not None and src.melody:
            d_out = out_c.melody[0].pitch - prev["out_last_pitch"]
            d_src = src.melody[0].pitch - prev["src_last_pitch"]
            oct_pen = 1.0 if abs(d_out - d_src) >= 9 else 0.0
        R["cont"] = float(np.exp(-boundary)) - 0.5 * oct_pen
        task += cfg.w_task["cont"] * R["cont"]
    # T1c repeat consistency
    if ref_tab is not None and ref_tab.notes:
        a, b = shape_string(tab), shape_string(ref_tab)
        sim = 1.0 - editdistance.eval(a, b) / max(len(a), len(b), 1)
        R["rep"] = min(sim, 0.9) / 0.9
        task += cfg.w_task["rep"] * R["rep"]
    # T2 difficulty
    if cond.get("diff", "any") != "any":
        lo, hi = level_interval(cond["diff"], ph)
        d = R["D"]
        dist = 0.0 if lo <= d <= hi else (lo - d if d < lo else d - hi)
        R["diff_ok"] = float(dist == 0.0)
        if cfg.diff_mode == "hybrid" and ph.get("d_pct"):
            # band reward (hard edge kept: dq_mlp lost adv CSR .95 -> .87 with the pure quantile target, the target
            # pulled adv down towards the band edge) times a dense in-band shaping towards the sampled quantile
            qd = float(np.interp(d, ph["d_pct"], np.linspace(0, 1, len(ph["d_pct"]))))
            tgt = float(cond.get("dq", {"beg": 1 / 6, "int": 0.5, "adv": 5 / 6}[cond["diff"]]))
            R["dq"] = qd
            band = 1.0 if dist == 0.0 else float(np.exp(-dist / ph.get("d_sigma", 0.3)))
            R["diff"] = band * (0.5 + 0.5 * float(np.exp(-abs(qd - tgt) / cfg.diff_qs)))
        elif cfg.diff_mode == "quantile" and ph.get("d_pct"):
            qd = float(np.interp(d, ph["d_pct"], np.linspace(0, 1, len(ph["d_pct"]))))
            tgt = float(cond.get("dq", {"beg": 1 / 6, "int": 0.5, "adv": 5 / 6}[cond["diff"]]))
            R["dq"] = qd
            R["diff"] = float(np.exp(-abs(qd - tgt) / cfg.diff_qs))
        elif cfg.diff_center:
            sig = ph.get("d_sigma", 0.3)
            if cond["diff"] == "int":  # narrow band: aim at its centre
                c, h = (lo + hi) / 2, (hi - lo) / 2
                R["diff"] = float(np.exp(-0.5 * ((d - c) / h) ** 2))
            else:  # aim a margin inside the band
                m = 0.25 * (ph.get("d_q67", 1.5) - ph.get("d_q33", 1.0))
                lo2, hi2 = (lo, hi - m) if cond["diff"] == "beg" else (lo + m, hi)
                dist2 = 0.0 if lo2 <= d <= hi2 else (lo2 - d if d < lo2 else d - hi2)
                R["diff"] = float(np.exp(-dist2 / sig))
        else:
            R["diff"] = float(np.exp(-dist / ph.get("d_sigma", 0.3)))
        task += cfg.w_task["diff"] * R["diff"]
    # T3 hand profile
    if any(cond.get(k, "any") != "any" for k in ("span", "barre", "maxfret")):
        hp = hand_profile_from_cond(cond)
        fh = viterbi(tab, hp)
        ok = all(fh.feasible)
        rh = r_play(fh, ph.get("c0")) if ok else 0.0
        R["hand_effort"] = rh
        if cfg.hand_mode == "hinge":
            rh = min(1.0, rh / cfg.play_hinge)
        elif cfg.hand_mode == "ok":
            rh = float(ok)
        R["hand"] = rh
        R["hand_ok"] = float(ok)
        task += cfg.w_task["hand"] * R["hand"]
    R["task"] = task
    R["total"] = base + task
    return R


def level_interval(level: str, ph: dict) -> tuple[float, float]:
    q1, q2 = ph.get("d_q33", 1.0), ph.get("d_q67", 1.5)
    return {"beg": (0.0, q1), "int": (q1, q2), "adv": (q2, 99.0)}[level]


def total_reward(tok: Tokenizer, gen_ids, src: Content, cond: dict, tuning, tempo, cfg: RewardConfig = RewardConfig(),
                 prev=None, ref_tab=None) -> dict:
    tab, err = gate_check(tok, gen_ids, src, tuning, tempo)
    if tab is None:
        return {"total": -1.0, "gate": 0.0, "err": err}
    R = score_tab(tab, src, cond, cfg, prev, ref_tab)
    R["gate"] = 1.0
    R["tab"] = tab
    return R
