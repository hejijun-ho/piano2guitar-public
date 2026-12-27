"""Viterbi fingering on fret geometry (§6.3.3). Shared physical model for R_play, D(y), R_hand, R_tempo, T1b.

State at a time point = index-finger fret p (plus implied finger assignment). Costs:
  state: physical span s = d(max fret) - d(min fretted fret) in mm; 0 if s <= s_comf, rising to 1 at s_max,
         infeasible beyond s_max or when the chord needs more fingers than available (index barre = 1 finger).
  transition: hand speed v = |d(p) - d(p')| / dt (dt from tempo); quadratic penalty above v_free, plus a
         small per-mm cost so the hand prefers to stay put.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from ..guitar import MAX_FRET, fret_mm
from ..score import Tab


@dataclass
class HandProfile:
    s_comf: float = 60.0      # mm, calibrated on GAPS (configs/physics.json)
    s_max: float = 105.0      # mm
    v_free: float = 400.0     # mm/s
    barre: bool = True
    max_fret: int = MAX_FRET  # absolute (capo included)
    fingers: int = 4
    move_cost: float = 0.02   # per 10 mm moved
    infeasible_cost: float = 3.0


@dataclass
class FingeringResult:
    cost: float
    T: int
    positions: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    speeds: list = field(default_factory=list)
    barres: list = field(default_factory=list)
    feasible: list = field(default_factory=list)
    state_costs: list = field(default_factory=list)
    trans_costs: list = field(default_factory=list)

    @property
    def feasible_rate(self) -> float:
        return float(np.mean(self.feasible)) if self.feasible else 1.0


_PHYS = None


def default_profile() -> HandProfile:
    global _PHYS
    if _PHYS is None:
        path = os.path.join(os.path.dirname(__file__), "../../configs/physics.json")
        _PHYS = json.load(open(path)) if os.path.exists(path) else {}
    hp = HandProfile()
    for k in ("s_comf", "s_max", "v_free"):
        if k in _PHYS:
            setattr(hp, k, _PHYS[k])
    return hp


def time_points(tab: Tab):
    """Group notes by onset -> list of (onset, [(string, abs_fret, is_open)])."""
    groups: dict[float, list] = {}
    for n in tab.notes:
        groups.setdefault(n.onset, []).append((n.string, n.fret + tab.capo, n.fret == 0))
    return sorted(groups.items())


def _states(group, hp: HandProfile, capo: int):
    """Feasible (p, state_cost, span, barre) for one time point; empty list if infeasible."""
    fretted = [(s, f) for s, f, op in group if not op]
    if not fretted:
        lo = max(1, capo + 1)
        return [(p, 0.0, 0.0, False) for p in range(lo, max(lo + 1, min(hp.max_fret, MAX_FRET) - 2))], True
    frets = [f for _, f in fretted]
    mn, mx = min(frets), max(frets)
    if mx > hp.max_fret:
        return [], False
    span = float(fret_mm(mx) - fret_mm(mn))
    if span > hp.s_max:
        return [], False
    sc = 0.0 if span <= hp.s_comf else (span - hp.s_comf) / (hp.s_max - hp.s_comf)
    count: dict[int, int] = {}
    for f in frets:
        count[f] = count.get(f, 0) + 1
    out = []
    for p in range(max(capo + 1, mn - 2), mn + 1):
        avail = hp.fingers - (mn - p)
        need, barre = 0, False
        for f, k in count.items():
            if f == p and k >= 2 and hp.barre:
                need += 1
                barre = True
            else:
                need += k
        if need <= avail:
            out.append((p, sc + 0.15 * barre + 0.05 * (mn - p), span, barre))
    return out, bool(out)


def viterbi(tab: Tab, hp: HandProfile | None = None, prev_pos: int | None = None) -> FingeringResult:
    hp = hp or default_profile()
    tps = time_points(tab)
    if not tps:
        return FingeringResult(0.0, 0)
    sec_per_q = 60.0 / max(tab.tempo, 1e-3)
    layers = []
    feas = []
    for _, g in tps:
        st, ok = _states(g, hp, tab.capo)
        if not ok:
            fretted = [f for _, f, op in g if not op]
            p = max(tab.capo + 1, min(fretted) if fretted else 1)
            span = float(fret_mm(max(fretted)) - fret_mm(min(fretted))) if fretted else 0.0
            st = [(min(p, MAX_FRET), hp.infeasible_cost, span, False)]
        layers.append(st)
        feas.append(ok)

    pos0 = np.array([s[0] for s in layers[0]])
    cost = np.array([s[1] for s in layers[0]])
    if prev_pos is not None:
        cost = cost + hp.move_cost * np.abs(fret_mm(pos0) - fret_mm(prev_pos)) / 10
    back = []
    tcosts_layer = []
    for t in range(1, len(layers)):
        prev = np.array([s[0] for s in layers[t - 1]])
        cur = np.array([s[0] for s in layers[t]])
        dt = max(tps[t][0] - tps[t - 1][0], 1 / 12) * sec_per_q
        dist = np.abs(fret_mm(cur)[None, :] - fret_mm(prev)[:, None])  # (P', P)
        v = dist / dt
        tc = hp.move_cost * dist / 10 + np.where(v > hp.v_free, ((v - hp.v_free) / hp.v_free) ** 2, 0.0)
        tot = cost[:, None] + tc
        bi = tot.argmin(0)
        cost = tot[bi, np.arange(len(cur))] + np.array([s[1] for s in layers[t]])
        back.append(bi)
        tcosts_layer.append((tc, v))

    j = int(cost.argmin())
    total = float(cost[j])
    path = [j]
    for bi in reversed(back):
        path.append(int(bi[path[-1]]))
    path.reverse()

    res = FingeringResult(total, len(layers), feasible=feas)
    for t, j in enumerate(path):
        p, sc, span, barre = layers[t][j]
        res.positions.append(p)
        res.spans.append(span)
        res.barres.append(barre)
        res.state_costs.append(sc)
        if t > 0:
            tc, v = tcosts_layer[t - 1]
            res.trans_costs.append(float(tc[path[t - 1], j]))
            res.speeds.append(float(v[path[t - 1], j]))
    return res


def r_play(res: FingeringResult, c0: float | None = None) -> float:
    """R_play = exp(-C*/(T c0))."""
    if res.T == 0:
        return 0.0
    c0 = c0 if c0 is not None else (_PHYS or {}).get("c0", 0.1)
    return float(np.exp(-res.cost / (res.T * c0)))


def difficulty(res: FingeringResult, hp: HandProfile | None = None) -> float:
    """D(y): weighted mean span, max hand speed, position height, barre rate (§5.2)."""
    hp = hp or default_profile()
    if res.T == 0:
        return 0.0
    span = np.mean(res.spans) / hp.s_max
    speed = (np.percentile(res.speeds, 95) if res.speeds else 0.0) / hp.v_free
    height = np.mean(fret_mm(np.array(res.positions))) / fret_mm(12)
    barre = np.mean(res.barres)
    return float(span + 0.5 * min(speed, 3.0) + height + barre)
