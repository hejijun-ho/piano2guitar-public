"""Fingering-only benchmark on GAPS test (MIDI-to-tab setting, as in Fretting-Transformer / MIDI-to-Tab):
given the exact notes of the real tab, assign strings/frets and measure tab accuracy = share of notes placed on the
same string as the ground truth (pitch + string determine the fret). Compares a lowest-fret baseline with the
physics DP that our pipeline uses (B1 / refinger / R_play)."""
import json
import sys
from multiprocessing import get_context

sys.path.insert(0, ".")
from p2g.baselines import refinger  # noqa: E402
from p2g.guitar import positions_for_pitch  # noqa: E402
from p2g.rewards.fingering import default_profile  # noqa: E402
from p2g.runner import load_split  # noqa: E402
from p2g.score import Tab, TabNote  # noqa: E402


def lowest_fret(tab: Tab) -> Tab:
    """Baseline of Fretting-Transformer: per onset, give each note (high to low) its lowest free fret."""
    hp = default_profile()
    by_on: dict[float, list] = {}
    for n in tab.notes:
        by_on.setdefault(n.onset, []).append(n)
    out = []
    for on, ns in by_on.items():
        used = set()
        for n in sorted(ns, key=lambda n: -n.pitch):
            opts = sorted((f, s) for s, f in positions_for_pitch(n.pitch, tab.tuning, tab.capo, hp.max_fret)
                          if s not in used)
            f, s = opts[0] if opts else (n.fret, n.string)
            used.add(s)
            out.append(TabNote(on, n.dur, s, f, n.pitch))
    return Tab(out, tab.bars, tab.tuning, tab.capo, tab.tempo)


def acc(ref: Tab, hyp: Tab):
    h = {}
    for n in hyp.notes:
        h.setdefault((round(n.onset * 48), n.pitch), []).append(n.string)
    ok = tot = 0
    for n in ref.notes:
        tot += 1
        ss = h.get((round(n.onset * 48), n.pitch), [])
        if n.string in ss:
            ok += 1
            ss.remove(n.string)
    return ok, tot


def one(x):
    t = x["tab"]
    r = {}
    for name, fn in (("lowest_fret", lowest_fret), ("dp_lb0.01", lambda z: refinger(z, 0.01)),
                     ("dp_lb0.05", lambda z: refinger(z, 0.05)), ("dp_lb0", lambda z: refinger(z, 0.0))):
        try:
            r[name] = acc(t, fn(t))
        except Exception:  # noqa: BLE001
            r[name] = (0, len(t.notes))
    return r


if __name__ == "__main__":
    test = [x for x in load_split("gaps", "test") if x["tab"].notes]
    with get_context("fork").Pool(28) as p:
        res = p.map(one, test, chunksize=8)
    out = {}
    for k in res[0]:
        ok = sum(r[k][0] for r in res)
        tot = sum(r[k][1] for r in res)
        out[k] = round(ok / tot, 4)
    out["n_windows"], out["n_notes"] = len(test), sum(r["lowest_fret"][1] for r in res)
    print(json.dumps(out))
    json.dump(out, open("results/fingering_bench.json", "w"), indent=1)
