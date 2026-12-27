"""E0 (§6.6): do the rewards measure what they claim? Real vs. artificially modified, AUC per reward variant.

Playability: pitch-preserving re-fingerings that widen spans / force fast jumps (content unchanged).
Melody/Harmony: reasonable edits (octave shift, key change, drop ornaments, anticipate chords by half a beat)
should keep scores high; unreasonable edits (shuffle melody order, another song's content, wrong notes) should drop.
"""
import json
import pickle
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from p2g.content import chord_tones, extract  # noqa: E402
from p2g.guitar import positions_for_pitch, fret_mm  # noqa: E402
from p2g.rewards import fingering as F  # noqa: E402
from p2g.rewards.harmony import r_harm, r_tex  # noqa: E402
from p2g.rewards.melody import importance, r_mel  # noqa: E402
from p2g.rewards.naive import r_mel_hungarian, r_mel_positional, r_play_local  # noqa: E402
from p2g.score import PNote, Tab, TabNote  # noqa: E402
from p2g.splits import DATA  # noqa: E402
from p2g.tokenizer import tab_pitch_notes  # noqa: E402


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    gt = (pos[:, None] > neg[None]).mean()
    eq = (pos[:, None] == neg[None]).mean()
    return float(gt + 0.5 * eq)


# ---------------- playability corruptions ----------------
def refinger(tab: Tab, rng, mode: str) -> Tab | None:
    groups = {}
    for n in tab.notes:
        groups.setdefault(n.onset, []).append(n)
    onsets = sorted(groups)
    new = []
    changed = 0
    for gi, on in enumerate(onsets):
        g = groups[on]
        if mode == "span" and len(g) >= 2 and rng.random() < 0.5:
            hi = max(g, key=lambda n: n.pitch)
            used = {n.string for n in g if n is not hi}
            others = [n.fret + tab.capo for n in g if n is not hi and n.fret > 0] or [hi.fret + tab.capo]
            opts = [(s, f) for s, f in positions_for_pitch(hi.pitch, tab.tuning, tab.capo) if s not in used and f > 0]
            if opts:
                s, f = max(opts, key=lambda o: max(abs(fret_mm(o[1] + tab.capo) - fret_mm(x)) for x in others))
                if (s, f) != (hi.string, hi.fret):
                    changed += 1
                g = [n for n in g if n is not hi] + [TabNote(hi.onset, hi.dur, s, f, hi.pitch)]
        elif mode == "jump" and gi % 2 == 1:
            g2, used = [], set()
            ok = True
            for n in sorted(g, key=lambda n: n.pitch):
                opts = [(s, f) for s, f in positions_for_pitch(n.pitch, tab.tuning, tab.capo)
                        if s not in used and f >= n.fret + 5]
                if not opts:
                    ok = False
                    break
                s, f = min(opts, key=lambda o: o[1])
                used.add(s)
                g2.append(TabNote(n.onset, n.dur, s, f, n.pitch))
            if ok:
                g = g2
                changed += 1
        new += g
    if changed < 2:
        return None
    new.sort(key=lambda n: (n.onset, -n.string))
    return Tab(new, tab.bars, tab.tuning, tab.capo, tab.tempo)


# ---------------- content edits (on pitch notes) ----------------
def mel_set(c):
    return {(m.onset, m.pitch) for m in c.melody}


def edit_notes(notes, c, kind, rng, other=None):
    mel = mel_set(c)
    if kind == "octave":
        return [PNote(n.onset, n.dur, n.pitch - 12) for n in notes]
    if kind == "key":
        k = rng.choice([-5, -3, -2, 2, 3, 5])
        return [PNote(n.onset, n.dur, n.pitch + k) for n in notes]
    if kind == "drop_orn":
        return [n for n in notes if not (n.dur <= 0.25 and (n.onset * 2) % 1 != 0)] or notes
    if kind == "anticipate":
        out = []
        for n in notes:
            if (n.onset, n.pitch) not in mel and n.onset % 2 == 0 and n.onset >= 0.5:
                out.append(PNote(n.onset - 0.5, n.dur, n.pitch))
            else:
                out.append(n)
        return out
    if kind == "shuffle_mel":
        mp = [p for _, p in sorted(mel)]
        rng.shuffle(mp)
        order = {on: p for (on, _), p in zip(sorted(mel), mp)}
        return [PNote(n.onset, n.dur, order[n.onset]) if (n.onset, n.pitch) in mel else n for n in notes]
    if kind == "other_song":
        return other
    if kind == "wrong_notes":
        return [PNote(n.onset, n.dur, n.pitch + rng.choice([-2, -1, 1, 2])) if rng.random() < 0.5 else n
                for n in notes]
    if kind == "wrong_acc":
        return [n if (n.onset, n.pitch) in mel or rng.random() >= 0.5
                else PNote(n.onset, n.dur, n.pitch + rng.choice([-2, -1, 1, 2])) for n in notes]
    if kind in ("drop_5th", "drop_3rd"):
        role = "5th" if kind == "drop_5th" else "3rd"
        out = []
        for n in notes:
            bi = max(i for i, (s, _) in enumerate(c.beats) if s <= n.onset + 1e-6) if c.beats else 0
            r = chord_tones(c.chords[bi]).get(n.pitch % 12) if c.beats else None
            if (n.onset, n.pitch) in mel or r != role:
                out.append(n)
        return out or notes
    raise ValueError(kind)


def binary_chord_match(src_c, out_notes, t):
    oc = extract(out_notes, src_c.bars)
    ok = n = 0
    for a, b in zip(src_c.chords, oc.chords):
        if a:
            n += 1
            ra = chord_tones(a)
            rb = chord_tones(b)
            ok += bool(rb) and {(pc + 0) % 12 for pc in ra} == {(pc - t) % 12 for pc in rb}
    return ok / max(n, 1)


if __name__ == "__main__":
    rng = random.Random(0)
    gaps = [x for x in pickle.load(open(f"{DATA}/processed/gaps.pkl", "rb")) if x["split"] in ("val", "test")]
    print("windows", len(gaps))
    res = {}

    # playability
    hp = F.default_profile()
    scores = {m: {"real": [], "span": [], "jump": []} for m in ("viterbi_mm", "local_mm", "local_fret")}
    for x in gaps:
        for kind in ("real", "span", "jump"):
            tab = x["tab"] if kind == "real" else refinger(x["tab"], rng, kind)
            if tab is None:
                continue
            scores["viterbi_mm"][kind].append(F.r_play(F.viterbi(tab, hp)))
            scores["local_mm"][kind].append(r_play_local(tab, hp))
            scores["local_fret"][kind].append(r_play_local(tab, hp, fret_count=True))
    res["playability"] = {m: {"mean_real": float(np.mean(s["real"])),
                              **{f"mean_{k}": float(np.mean(s[k])) for k in ("span", "jump")},
                              **{f"auc_{k}": auc(s["real"], s[k]) for k in ("span", "jump")}}
                          for m, s in scores.items()}
    print(json.dumps(res["playability"], indent=1), flush=True)

    # melody / harmony
    sets = {
        "melody": (["octave", "key", "drop_orn", "anticipate"], ["shuffle_mel", "other_song", "wrong_notes"]),
        "harmony": (["octave", "key", "drop_orn", "anticipate", "drop_5th"], ["other_song", "wrong_acc", "drop_3rd"]),
    }
    edits = sorted({e for g, b in sets.values() for e in g + b})
    mvars = {"monotonic": r_mel, "positional": r_mel_positional, "hungarian": r_mel_hungarian}
    hvars = ["harm_weighted_aligned", "harm_weighted_noalign", "harm_binary", "tex"]
    ms = {k: {e: [] for e in edits} for k in list(mvars) + hvars}
    for i, x in enumerate(gaps):
        src_notes = tab_pitch_notes(x["tab"])
        c = x["content"]
        w = importance(c.melody, c.bars)
        other_x = gaps[(i + len(gaps) // 2) % len(gaps)]
        other = [n for n in tab_pitch_notes(other_x["tab"]) if n.onset < c.bars[-1].start + c.bars[-1].length]
        for e in edits:
            out = edit_notes(src_notes, c, e, rng, other)
            oc = extract(out, c.bars)
            t = 0
            for name, fn in mvars.items():
                v, tt = fn(c.melody, w, oc.melody)
                ms[name][e].append(v)
                if name == "monotonic":
                    t = tt
            ms["harm_weighted_aligned"][e].append(r_harm(c, out, t, align=True))
            ms["harm_weighted_noalign"][e].append(r_harm(c, out, t, align=False))
            ms["harm_binary"][e].append(binary_chord_match(c, out, t))
            ms["tex"][e].append(r_tex(c, out, t))
    res["content"] = {}
    for name, d in ms.items():
        reasonable, unreasonable = sets["melody" if name in mvars else "harmony"]
        good = np.concatenate([d[e] for e in reasonable])
        bad = np.concatenate([d[e] for e in unreasonable])
        res["content"][name] = {"auc_reasonable_vs_unreasonable": auc(good, bad),
                                **{f"mean_{e}": round(float(np.mean(d[e])), 4) for e in reasonable + unreasonable}}
    print(json.dumps(res["content"], indent=1))
    json.dump(res, open("results/e0_reward_validation.json", "w"), indent=1)
