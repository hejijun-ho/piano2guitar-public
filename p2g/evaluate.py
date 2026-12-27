"""Objective metrics (§7). Rewards and evaluation are separate: MA/CA/CC are stricter than the rewards."""
from __future__ import annotations

from collections import defaultdict

import editdistance
import numpy as np

from .content import chord_of, chord_tones, extract
from .guitar import STANDARD_TUNING
from .rewards.melody import melody_f1_strict, octave_drift
from .rewards.total import RewardConfig, level_interval, physics, shape_string, total_reward
from .tokenizer import tab_pitch_notes


def sample_meta(x):
    """(content, bars, tuning, tempo) for a GAPS window or a POP909 segment."""
    if "tab" in x:
        return x["content"], x["tab"].bars, x["tab"].tuning, x["tab"].tempo
    return x["content"], x["bars"], STANDARD_TUNING, x["tempo"]


def chord_accuracy(src, out_c, t):
    n = ok = 0
    for a, b in zip(src.chords, out_c.chords):
        if not a:
            continue
        n += 1
        ra, qa = chord_of(a)
        rb, qb = chord_of(b)
        ok += rb is not None and (rb - t) % 12 == ra and qa == qb
    return ok / max(n, 1)


def content_coverage(src, out_notes, t):
    mel = {(round(m.onset * 12), m.pitch % 12) for m in src.melody}
    have = {(round(n.onset * 12), (n.pitch - t) % 12) for n in out_notes}
    mel_rec = len(mel & have) / max(len(mel), 1)
    roots = thirds = n_seg = n3 = 0
    for a, b, ch in src.segments():
        tones = chord_tones(ch)
        if not tones:
            continue
        pcs = {(n.pitch - t) % 12 for n in out_notes if n.onset < b - 1e-6 and n.onset + n.dur > a + 1e-6}
        n_seg += 1
        roots += any(pc in pcs for pc, r in tones.items() if r == "root")
        th = [pc for pc, r in tones.items() if r == "3rd"]
        if th:
            n3 += 1
            thirds += any(pc in pcs for pc in th)
    parts = [mel_rec] + ([roots / n_seg] if n_seg else []) + ([thirds / n3] if n3 else [])
    return float(np.mean(parts))


from .rewards.style import idiom_features  # noqa: E402,F401  (shared with R_style)

IDIOM_FEATS = ("f_mean_fret", "f_poly", "f_open", "f_density", "f_chord_frac", "f_bass_frac", "f_range")


def idiom_distance(rows: list[dict], ref_rows: list[dict], bins: int = 20) -> dict:
    """MGEval-style: per feature, 1 - overlapping area of normalised histograms (shared bins from the reference)."""
    out = {}
    for f in IDIOM_FEATS:
        a = np.array([r[f] for r in rows if f in r])
        b = np.array([r[f] for r in ref_rows if f in r])
        if len(a) == 0 or len(b) == 0:
            continue
        lo, hi = np.percentile(np.concatenate([a, b]), [0.5, 99.5])
        edges = np.linspace(lo, hi + 1e-9, bins + 1)
        ha = np.histogram(np.clip(a, lo, hi), edges)[0] / len(a)
        hb = np.histogram(np.clip(b, lo, hi), edges)[0] / len(b)
        out[f] = float(1 - np.minimum(ha, hb).sum())
    out["idiom_dist"] = float(np.mean(list(out.values()))) if out else float("nan")
    return out


def shortcut_probes(src, out_c, tab, t: int) -> dict:
    """Behaviour probes that no reward term optimises directly (to catch shortcuts the rewards let through):
    mel_P / mel_R  strict melody precision / recall (filler notes above the melody lower P; dropped melody lowers R)
    shape_rep      share of consecutive onsets that repeat the previous left-hand shape (strumming one shape)
    mono_frac      share of onsets with a single note (melody-only texture)
    beat_cov       share of beats with at least one onset (long rests / sustained-only output)"""
    a = {(round(x.onset * 12), x.pitch % 12) for x in src.melody}
    b = {(round(x.onset * 12), (x.pitch - t) % 12) for x in out_c.melody}
    tp = len(a & b)
    groups: dict = {}
    for n in tab.notes:
        groups.setdefault(n.onset, []).append((n.string, n.fret))
    shapes = [tuple(sorted(v)) for _, v in sorted(groups.items())]
    ons = sorted(groups)
    cov = [any(s - 1e-6 <= o < s + ln - 1e-6 for o in ons) for s, ln in src.beats]
    return {"mel_P": tp / max(len(b), 1), "mel_R": tp / max(len(a), 1),
            "shape_rep": float(np.mean([x == y for x, y in zip(shapes, shapes[1:])])) if len(shapes) > 1 else 0.0,
            "mono_frac": float(np.mean([len(v) == 1 for v in groups.values()])) if groups else 0.0,
            "beat_cov": float(np.mean(cov)) if cov else 0.0}


def score_one(tok, x, gen_ids, cond: dict, cfg: RewardConfig = RewardConfig()) -> dict:
    content, bars, tuning, tempo = sample_meta(x)
    R = total_reward(tok, gen_ids, content, cond, tuning, tempo, cfg)
    m = {"gate": R.get("gate", 0.0), "total": R["total"]}
    if R.get("gate") != 1.0:
        m.update(PR=0.0, MA=0.0, CA=0.0, CC=0.0, base=0.0, pass1=0.0, err=R.get("err"))
        if cond.get("diff", "any") != "any":
            m["csr_diff"] = 0.0
        if any(cond.get(k, "any") != "any" for k in ("span", "barre", "maxfret")):
            m["csr_hand"] = 0.0
        return m
    tab = R["tab"]
    out_notes = tab_pitch_notes(tab)
    out_c = extract(out_notes, bars)
    ma, t_ma = melody_f1_strict(content.melody, out_c.melody)
    t = R["t"]
    m.update(PR=R["play_feasible"], MA=ma, CA=max(chord_accuracy(content, out_c, tt) for tt in range(12)),
             CC=content_coverage(content, out_notes, t), base=R["base"], D=R["D"],
             pass1=float(R["base"] >= cfg.floor), oct_drift=octave_drift(content.melody, out_c.melody, t),
             n_notes=len(tab.notes), poly=len(tab.notes) / max(len({n.onset for n in tab.notes}), 1),
             open_ratio=float(np.mean([n.fret == 0 for n in tab.notes])),
             mean_fret=float(np.mean([n.fret + tab.capo for n in tab.notes])), capo=tab.capo)
    m.update(idiom_features(tab))
    m.update(shortcut_probes(content, out_c, tab, t_ma))
    for k in ("mel", "harm", "play", "tex", "idiom", "style", "hand", "diff", "hand_ok", "diff_ok", "tc"):
        if k in R:
            m["r_" + k] = R[k]
    if cond.get("diff", "any") != "any":
        m["csr_diff"] = R.get("diff_ok", 0.0)
    if any(cond.get(k, "any") != "any" for k in ("span", "barre", "maxfret")):
        m["csr_hand"] = R.get("hand_ok", 0.0)
    m["_shapes"] = shape_string(tab)
    return m


def aggregate(rows: list[dict], groups: list[list[int]] | None = None) -> dict:
    """Mean of numeric metrics; with groups (G samples per input) also Worst-of-G and diversity."""
    agg = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not k.startswith("_"):
                agg[k].append(float(v))
    out = {k: float(np.mean(v)) for k, v in agg.items()}
    errs = defaultdict(int)
    for r in rows:
        if r.get("err"):
            errs[r["err"]] += 1
    if errs:
        out["errors"] = dict(errs)
    if groups:
        for k in ("MA", "CA", "PR", "base"):
            out[f"worst_{k}"] = float(np.mean([min(rows[i][k] for i in g) for g in groups]))
            out[f"std_{k}"] = float(np.mean([np.std([rows[i][k] for i in g]) for g in groups]))
        divs, nshapes = [], []
        for g in groups:
            sh = [rows[i].get("_shapes") for i in g if rows[i].get("_shapes")]
            if len(sh) >= 2:
                d = [editdistance.eval(a, b) / max(len(a), len(b), 1) for i, a in enumerate(sh) for b in sh[i + 1:]]
                divs.append(np.mean(d))
                nshapes.append(len({s for x in sh for s in x}) / len(sh))
        if divs:
            out["diversity"] = float(np.mean(divs))
            out["shapes_per_sample"] = float(np.mean(nshapes))
    return out


def difficulty_monotonicity(rows_by_level: dict[str, list[dict]]) -> float:
    """Spearman correlation between requested level (beg<int<adv) and measured D(y)."""
    from scipy.stats import spearmanr
    xs, ys = [], []
    for lv, rows in rows_by_level.items():
        for r in rows:
            if "D" in r:
                xs.append({"beg": 0, "int": 1, "adv": 2}[lv])
                ys.append(r["D"])
    return float(spearmanr(xs, ys).statistic) if len(set(xs)) > 1 else float("nan")


def levels():
    ph = physics()
    return {lv: level_interval(lv, ph) for lv in ("beg", "int", "adv")}
