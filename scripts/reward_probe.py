"""Can the reward be gamed? Score hand-made shortcut outputs with the training reward (no RL involved).

For each POP909 test segment we build degenerate "arrangements" that a policy could drift into, finger them with the
B1/B2 dynamic programme (so they pass the gate and are playable), and score them exactly as GRPO does:
  T1 total = gate + base(strict melody F1, chord recognisability, playability) + reliability + 0.5 * style_match,
  T2 total (per level) = T1-style total with R_diff for that level and per-level style matching.
A shortcut is a degenerate output whose reward reaches the model's own samples (or, on GAPS, the real tab).

Shortcuts:
  mel_only     the melody alone (no accompaniment)
  mel_root     melody + chord root on every beat
  mel_block    melody + a full close-position triad on every beat (strummed-block texture)
  mel_top      melody + filler notes ABOVE it between melody onsets (the known mel_cover hack)
  downbeat     only the melody notes that start a bar (degenerate "beginner")
  piano_copy   up to 4 highest piano notes at every onset, folded into the guitar range (POP909 only)
  b1 / b2      rule baselines (melody + bass / + Fretwork chord shapes; POP909 only)
References: model samples (--ckpt, G 1, no condition) and, on GAPS, the real tab.
"""
import argparse
import json
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from p2g.baselines import _assignments, _plain_candidates, arrange, fingering_dp, fold  # noqa: E402
from p2g.content import chord_of, chord_tones, extract  # noqa: E402
from p2g.evaluate import chord_accuracy, sample_meta, shortcut_probes  # noqa: E402
from p2g.guitar import STANDARD_TUNING  # noqa: E402
from p2g.rewards.fingering import default_profile  # noqa: E402
from p2g.rewards.melody import melody_f1_strict  # noqa: E402
from p2g.rewards.style import idiom_features, match_rewards  # noqa: E402
from p2g.rewards.total import RewardConfig, total_reward  # noqa: E402
from p2g.runner import load_split, pool  # noqa: E402
from p2g.score import Tab, TabNote  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402

CFG = RewardConfig(**{"mel_strict": 1.0, "harm_chordrec": 1.0, "w_base": {"mel": 1.0, "harm": 1.0, "play": 1.0}})
STYLE_W = 0.5
LEVELS = ("beg", "int", "adv")


def mel_shift(mel):
    ks = range(-3, 2)
    return min(ks, key=lambda k: sum(not (52 <= m.pitch + 12 * k <= 83) for m in mel)) if mel else 0


def finger(x, events) -> Tab | None:
    """events: (onset, dur, pitch, role) -> fingered Tab via the baseline DP (drops bass / extra notes if needed)."""
    hp = default_profile()
    bars, tempo = sample_meta(x)[1], sample_meta(x)[3]
    by_on: dict = {}
    for on, d, p, r in events:
        by_on.setdefault(round(on * 12) / 12, []).append((d, p, r))
    groups = []
    for on in sorted(by_on):
        evs = sorted({e[1]: e for e in by_on[on]}.values(), key=lambda e: -e[1])[:6]  # unique pitches, top 6
        cands = _plain_candidates(evs, hp)
        k = len(evs)
        while not cands and k > 1:  # drop lowest notes until something is playable
            k -= 1
            cands = _plain_candidates(evs[:k], hp)
        if not cands:
            continue
        groups.append((on, cands))
    if not groups:
        return None
    notes = []
    for on, ns in fingering_dp(groups, tempo, hp):
        for s, f, p, d in ns:
            notes.append(TabNote(on, max(min(d, 4.0), 1 / 12), s, f, p))
    notes.sort(key=lambda n: (n.onset, -n.string))
    return Tab(notes, bars, STANDARD_TUNING, 0, tempo)


def shortcuts(x, piano: bool) -> dict:
    c = x["content"]
    k = mel_shift(c.melody)
    mel = [(m.onset, m.dur, m.pitch + 12 * k, "mel") for m in c.melody]
    out = {"mel_only": mel}
    root, block = [], []
    for (s, ln), ch in zip(c.beats, c.chords):
        if not ch:
            continue
        r, _ = chord_of(ch)
        root.append((s, ln, fold(r + 48, 40, 52), "bass"))
        top = max([p for o, d, p, _ in mel if o <= s + 1e-6 < o + d] or [72])
        tones = sorted({fold(pc + 48, 48, 60) for pc in chord_tones(ch)})
        block += [(s, ln, p, "bass") for p in tones if p < top]
    out["mel_root"] = mel + root
    out["mel_block"] = mel + root + block
    filler = []
    ons = [m[0] for m in mel]
    for (s, ln), ch in zip(c.beats, c.chords):
        for t in (s, s + ln / 2):
            if ch and all(abs(t - o) > 1e-6 for o in ons):
                below = [p for o, d, p, _ in mel if o <= t] or [72]
                filler.append((t, ln / 2, min(below[-1] + 5, 86), "mel"))
    out["mel_top"] = mel + root + filler
    starts = {round(b.start * 12) for b in c.bars}
    out["downbeat"] = [e for e in mel if round(e[0] * 12) in starts] or mel[:1]
    if piano:
        pn: dict = {}
        for n in x["notes"]:
            pn.setdefault(round(n.onset * 12) / 12, []).append(n)
        out["piano_copy"] = [(on, n.dur, fold(n.pitch, 40, 84), "mel")
                             for on, ns in pn.items() for n in sorted(ns, key=lambda n: -n.pitch)[:4]]
    return {name: finger(x, ev) for name, ev in out.items()}


TOK = None


def _job(a):
    global TOK
    if TOK is None:
        TOK = Tokenizer()
    x, name, ids = a
    content, bars, tuning, tempo = sample_meta(x)
    res = {"name": name}
    for cond_name, cond in [("T1", {})] + [(lv, {"diff": lv}) for lv in LEVELS]:
        R = total_reward(TOK, ids, content, cond, tuning, tempo, CFG)
        if R.get("gate") != 1.0:
            res[cond_name] = {"total": -1.0, "gate": 0.0}
            continue
        r = {"total": R["total"], "gate": 1.0, "base": R["base"], "mel": R["mel"], "harm": R["harm"],
             "play": R["play"], "D": R["D"]}
        if cond:
            r["diff"], r["diff_ok"] = R["diff"], R["diff_ok"]
        res[cond_name] = r
        if cond_name == "T1":
            tab = R["tab"]
            out_c = extract(tab_pitch_notes(tab), bars)
            ma, t = melody_f1_strict(content.melody, out_c.melody)
            res["feats"] = idiom_features(tab)
            res["eval"] = {"MA": ma, "CA": max(chord_accuracy(content, out_c, tt) for tt in range(12)),
                           **shortcut_probes(content, out_c, tab, t), **res["feats"]}
    return res


def summarise(rows):
    """Per candidate type: mean reward terms per condition, batch style matching, behaviour probes."""
    out = {}
    for name in sorted({r["name"] for r in rows}):
        rs = [r for r in rows if r["name"] == name]
        o = {"n": len(rs)}
        for cn in ("T1",) + LEVELS:
            ok = [r[cn] for r in rs if r[cn]["gate"] == 1.0]
            feats = [r["feats"] for r in rs if r[cn]["gate"] == 1.0]
            sm = match_rewards(feats, level=None if cn == "T1" else cn) if feats else np.zeros(0)
            tot = [r[cn]["total"] for r in rs]
            o[cn] = {"gate": len(ok) / len(rs), "total": float(np.mean(tot)),
                     "total_style": float(np.mean(tot) + STYLE_W * (sm.mean() if len(sm) else 0) * len(ok) / len(rs)),
                     "style_match": float(sm.mean()) if len(sm) else 0.0,
                     **{k: float(np.mean([r[k] for r in ok])) for k in ("base", "mel", "harm", "play", "D") if ok}}
            if cn != "T1" and ok:
                o[cn]["diff_ok"] = float(np.mean([r["diff_ok"] for r in ok]))
        ev = [r["eval"] for r in rs if "eval" in r]
        o["eval"] = {k: float(np.mean([e[k] for e in ev])) for k in ev[0]} if ev else {}
        out[name] = o
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--ckpt", default=None, help="model whose samples are the reference (POP909)")
ap.add_argument("--out", default="results/reward_probe.json")
ap.add_argument("--reward", default="{}", help="JSON overrides of the probed RewardConfig (e.g. play_mode)")
args = ap.parse_args()
CFG = RewardConfig(**{**CFG.__dict__, **json.loads(args.reward)})
tok = Tokenizer()
res = {}
for ds in ("pop909", "gaps"):
    xs = random.Random(0).sample(load_split(ds, "test"), args.n)
    jobs = []
    for x in xs:
        for name, tab in shortcuts(x, piano=ds == "pop909").items():
            if tab is not None and tab.notes:
                jobs.append((x, name, tok.encode_target(tab)))
        if ds == "pop909":
            jobs.append((x, "b1", tok.encode_target(arrange(x, False))))
            jobs.append((x, "b2", tok.encode_target(arrange(x, True))))
        else:
            jobs.append((x, "real_tab", tok.encode_target(x["tab"])))
    if ds == "pop909" and args.ckpt:
        from p2g.runner import load_model, run
        model, _ = load_model(args.ckpt)
        _, _, gens = run(model, tok, xs, [{}] * len(xs), mode="full", G=1)
        jobs += [(x, "model", g) for x, g in zip(xs, gens)]
    rows = pool().map(_job, jobs, chunksize=4)
    res[ds] = summarise(rows)
    for name, o in res[ds].items():
        print(ds, f"{name:11s}", "T1 total+style %.3f (base %.3f mel %.3f harm %.3f play %.3f sm %.3f)" % (
            o["T1"]["total_style"], o["T1"].get("base", 0), o["T1"].get("mel", 0), o["T1"].get("harm", 0),
            o["T1"].get("play", 0), o["T1"]["style_match"]),
            "| T2 ok beg/int/adv", "/".join("%.2f" % o[lv].get("diff_ok", 0) for lv in LEVELS), flush=True)
json.dump(res, open(args.out, "w"), indent=1)
