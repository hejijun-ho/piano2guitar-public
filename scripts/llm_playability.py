"""LLM-as-judge for guitar playability (12-16).

No guitarists are available to play our tabs, so a language model reads each 8-bar passage as tablature (string/fret
per note, tempo, durations) and judges whether a competent player can play it as written. Not a replacement for
players; to see whether the judge is worth anything, every run includes controls with known answers:
  gaps      - real human guitar arrangements (GAPS test split): should come out playable / idiomatic
  scramble  - the same GAPS passages with every note moved to the worst alternative string/fret (same pitches):
              should come out much worse. If the judge cannot separate these two, its verdicts on our outputs mean nothing.
Items are blind (system names hidden, order shuffled), and a subset is judged twice (test-retest).

  python scripts/llm_playability.py build  --tabs out/e2e_judge --gaps 30 --out results/llm_play/items.jsonl
  python scripts/llm_playability.py pilot  --items results/llm_play/items.jsonl --n 6     # synchronous, a few items
  python scripts/llm_playability.py submit --items results/llm_play/items.jsonl           # Batch API (50% price)
  python scripts/llm_playability.py collect --items results/llm_play/items.jsonl          # waits, writes results
  python scripts/llm_playability.py report --items results/llm_play/items.jsonl

Credentials: ANTHROPIC_API_KEY, or a key file at ~/.anthropic_key (chmod 600) that is read into the environment.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

MODEL = "claude-opus-5-5"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
STD = (64, 59, 55, 50, 45, 40)  # string 1 (high e) .. 6 (low E)

SYSTEM = """You are an experienced guitar teacher who arranges and plays fingerstyle and classical guitar. You will be \
shown an 8-bar passage written as guitar tablature, with the exact fingering (string and fret of every note), tempo \
and note durations. Judge only the physical playability on a standard 6-string guitar, as written, at the given tempo \
— not whether it sounds good.

Things to check: fret span of notes that sound together or must be held together (left-hand stretch; spans above \
about 4 frets in low positions are hard, above about 6 are usually impossible); position shifts between consecutive \
notes relative to the time available at this tempo; two notes on one string at once (impossible); notes that must be \
held while others are played; how many notes are plucked at once and how fast the right hand must move; whether \
the fingering uses positions and open strings the way guitarists normally do.

Be concrete: point to the bar and beat of each real problem. Do not invent problems in passages that are fine, and \
do not excuse problems because the music is pleasant. Bars are numbered from 1 within the passage."""

SCHEMA = {
    "type": "object",
    "properties": {
        "problem_spots": {"type": "array", "items": {
            "type": "object",
            "properties": {"bar": {"type": "integer"}, "beat": {"type": "number"},
                           "issue": {"type": "string"},
                           "severity": {"type": "string", "enum": ["awkward", "very_hard", "impossible"]}},
            "required": ["bar", "beat", "issue", "severity"], "additionalProperties": False}},
        "playable_at_tempo": {"type": "string", "enum": ["yes", "with_practice", "no"]},
        "difficulty": {"type": "string", "enum": ["beginner", "intermediate", "advanced", "beyond_advanced"]},
        "playability_score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "idiomatic_score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "summary": {"type": "string"},
    },
    "required": ["problem_spots", "playable_at_tempo", "difficulty", "playability_score", "idiomatic_score", "summary"],
    "additionalProperties": False,
}
SCALE = """Scores: playability_score 5 = comfortable for an intermediate player, 4 = playable with some practice, \
3 = hard spots that need real work or a slower tempo, 2 = some spots a skilled player could not play as written, \
1 = largely unplayable as written. idiomatic_score 5 = reads like it was written by a guitarist, 1 = clearly not \
written for guitar (keyboard-style voicings, random positions)."""


def pname(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def render(t: dict, b0: int, b1: int) -> str:
    """Tab dict (from e2e_audio --save_tab) -> header + ASCII tablature (16th-note grid) + exact event list."""
    tun = tuple(t.get("tuning") or STD)
    bars = t["bars"][b0:b1]
    lines = [f"Tempo: {t['tempo']:.0f} quarter notes per minute. Capo: {t['capo'] or 'none'}. Tuning (string 1..6): "
             + " ".join(pname(p) for p in tun) + ("" if tun == STD else "  (non-standard)") + ".",
             "Fret numbers are relative to the capo. String 1 = highest (thin e), string 6 = lowest.", ""]
    names = ["e", "B", "G", "D", "A", "E"] if tun == STD else [NAMES[p % 12] for p in tun]
    events = []
    for k in range(0, len(bars), 2):  # two bars per tab system
        rows = [[] for _ in range(6)]
        count, head = [], []
        for j, (bs, bl, num, den) in enumerate(bars[k:k + 2]):
            ncol = max(1, round(bl * 4))
            grid = [["---"] * ncol for _ in range(6)]
            for on, du, s, f, p in t["notes"]:
                if bs - 1e-6 <= on < bs + bl - 1e-6:
                    c = min(ncol - 1, round((on - bs) * 4))
                    grid[s - 1][c] = str(f).ljust(3, "-")
                    events.append((k + j + 1, (on - bs) + 1, s, f, p, du))
            for s in range(6):
                rows[s].append("".join(grid[s]))
            count.append("".join(("1234567890"[c // 4] if c % 4 == 0 else "e+a"[c % 4 - 1]).ljust(3) for c in range(ncol)))
            head.append(f"bar {k + j + 1} ({num}/{den})".ljust(ncol * 3))
        lines.append("   " + " ".join(head))
        for s in range(6):
            lines.append(f"{names[s]} |" + "|".join(rows[s]) + "|")
        lines.append("   " + " ".join(count))
        lines.append("")
    lines.append("Exact events (bar, beat: string/fret = pitch, held for N quarter notes):")
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    cur = None
    for bar, beat, s, f, p, du in events:
        key = (bar, round(beat, 3))
        if key != cur:
            lines.append(f"bar {bar} beat {beat:.2f}:")
            cur = key
        lines[-1] += f"  s{s}/f{f}={pname(p)} ({du:.2f})"
    return "\n".join(lines)


def window(t: dict, nbars: int = 8, prefer: int = 8) -> tuple[int, int] | None:
    nb = len(t["bars"])
    if nb < nbars:
        return None
    b0 = prefer if nb >= prefer + nbars else (nb - nbars) // 2
    return b0, b0 + nbars


def scramble(t: dict, seed: int) -> dict:
    """Same pitches, worst alternative positions: each onset group moved far from the previous one, chords spread."""
    from p2g.guitar import positions_for_pitch
    rng = random.Random(seed)
    tun = tuple(t.get("tuning") or STD)
    groups = {}
    for n in t["notes"]:
        groups.setdefault(round(n[0], 4), []).append(list(n))
    out, prev = [], 0.0
    for on in sorted(groups):
        g, used, frets = groups[on], set(), []
        target = 12.0 if prev < 6 else 0.5
        for n in sorted(g, key=lambda n: n[4]):
            cands = [(s, f) for s, f in positions_for_pitch(n[4], tuning=tun, capo=t["capo"] or 0) if s not in used]
            if not cands:
                out.append(n)
                continue
            rng.shuffle(cands)
            s, f = max(cands, key=lambda sf: abs(sf[1] - (frets[-1] if frets else prev)) - abs(sf[1] - target) * .5)
            used.add(s)
            frets.append(f)
            out.append([n[0], n[1], s, f, n[4]])
        prev = sum(frets) / len(frets) if frets else prev
    return dict(t, notes=out)


def gaps_tabs(n: int, seed: int = 0) -> list[dict]:
    from p2g.musicxml_tab import parse_tab
    from p2g.splits import gaps_items
    items = [it for it in gaps_items() if it[2] == "test"]
    random.Random(seed).shuffle(items)
    out = []
    for gid, path, split, tempo in items:
        try:
            tab = parse_tab(path, tempo_default=tempo)
        except Exception as e:  # noqa: BLE001 - malformed score: skip it
            print("skip", gid, e)
            continue
        if len(tab.bars) < 16 or len(tab.notes) < 40:
            continue
        mid = len(tab.bars) // 2 - 4
        t = {"song": f"gaps{gid}", "tempo": tab.tempo, "capo": tab.capo, "tuning": list(tab.tuning),
             "bars": [[b.start, b.length, b.num, b.den] for b in tab.bars],
             "notes": [[x.onset, x.dur, x.string, x.fret, x.pitch] for x in tab.notes]}
        t["window"] = (mid, mid + 8)
        out.append(t)
        if len(out) >= n:
            break
    return out


def system_of(t: dict) -> str:
    cond = json.loads(t["cond"]).get("diff", "") if t.get("cond") else ""
    lis = "lis" if t.get("lis") else ""
    return "_".join(x for x in (t["mode"], cond, lis) if x)


def build(a):
    items = []
    for d in a.tabs:
        for f in sorted(glob.glob(os.path.join(d, "*.tab.json"))):
            t = json.load(open(f))
            w = window(t)
            if w is None:
                continue
            items.append({"system": system_of(t), "song": str(t["song"]), "window": w, "text": render(t, *w)})
    for t in gaps_tabs(a.gaps):
        w = t["window"]
        items.append({"system": "control_gaps", "song": t["song"], "window": w, "text": render(t, *w)})
        items.append({"system": "control_scramble", "song": t["song"], "window": w,
                      "text": render(scramble(t, hash(t["song"]) % 1000), *w)})
    rng = random.Random(a.seed)
    rng.shuffle(items)
    for it in rng.sample(items, int(len(items) * a.retest)):  # test-retest copies
        items.append(dict(it, retest=True))
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["id"] = "p" + hashlib.sha1(f"{a.seed}|{i}|{it['system']}|{it['song']}".encode()).hexdigest()[:12]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    from collections import Counter
    print(len(items), "items", Counter(it["system"] for it in items))
    print("example:\n" + items[0]["text"][:3000])


def client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        kf = os.path.expanduser("~/.anthropic_key")
        if os.path.exists(kf):
            os.environ["ANTHROPIC_API_KEY"] = open(kf).read().strip()
    return anthropic.Anthropic()


def params(it: dict) -> dict:
    return dict(model=MODEL, max_tokens=16000, system=SYSTEM + "\n\n" + SCALE,
                output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": "Passage:\n\n" + it["text"]}])


def parse_msg(msg) -> dict:
    if msg.stop_reason == "refusal":
        return {"error": "refusal"}
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        return {"error": "bad_json", "raw": text[:500]}
    out["usage"] = {"in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
    return out


def load(path):
    return [json.loads(x) for x in open(path)]


def res_path(items_path):
    return items_path.replace(".jsonl", ".results.jsonl")


def pilot(a):
    import anthropic
    c = client()
    items = load(a.items)
    want = ["control_gaps", "control_scramble"] + sorted({it["system"] for it in items} - {"control_gaps", "control_scramble"})
    pick, seen = [], {}
    for it in items:  # a few of each kind, controls first
        if not it.get("retest") and seen.get(it["system"], 0) < max(1, a.n // len(want)):
            seen[it["system"]] = seen.get(it["system"], 0) + 1
            pick.append(it)
    with open(res_path(a.items).replace(".results", ".pilot"), "w") as fh:
        for it in pick:
            try:
                r = parse_msg(c.messages.create(**params(it)))
            except anthropic.APIStatusError as e:
                r = {"error": f"api {e.status_code}: {e.message}"}
            fh.write(json.dumps({"id": it["id"], "system": it["system"], **r}) + "\n")
            print(it["system"], it["song"], {k: r.get(k) for k in ("playable_at_tempo", "difficulty", "playability_score",
                                                                   "idiomatic_score", "usage", "error")})
            print("   ", (r.get("summary") or "")[:300])


def submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    c = client()
    items = load(a.items)
    b = c.messages.batches.create(requests=[Request(custom_id=it["id"], params=MessageCreateParamsNonStreaming(**params(it)))
                                            for it in items])
    open(a.items + ".batch", "w").write(b.id)
    print("batch", b.id, b.processing_status, len(items), "requests")


def collect(a):
    c = client()
    bid = open(a.items + ".batch").read().strip()
    while True:
        b = c.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        print(time.strftime("%H:%M"), b.processing_status, b.request_counts, flush=True)
        time.sleep(120)
    by = {it["id"]: it for it in load(a.items)}
    n = 0
    with open(res_path(a.items), "w") as fh:
        for r in c.messages.batches.results(bid):
            it = by[r.custom_id]
            out = parse_msg(r.result.message) if r.result.type == "succeeded" else {"error": r.result.type}
            fh.write(json.dumps({"id": r.custom_id, "system": it["system"], "song": it["song"],
                                 "retest": it.get("retest", False), **out}) + "\n")
            n += 1
    print("wrote", n, "results ->", res_path(a.items))


def report(a):
    import numpy as np
    from collections import defaultdict
    rs = [r for r in load(res_path(a.items)) if "error" not in r]
    first = [r for r in rs if not r["retest"]]
    by = defaultdict(list)
    for r in first:
        by[r["system"]].append(r)
    summ = {}
    for s, L in sorted(by.items()):
        ps = np.array([r["playability_score"] for r in L], float)
        summ[s] = {"n": len(L), "playability": round(ps.mean(), 2), "se": round(ps.std(ddof=1) / np.sqrt(len(L)), 2) if len(L) > 1 else None,
                   "idiomatic": round(float(np.mean([r["idiomatic_score"] for r in L])), 2),
                   "playable_yes": round(float(np.mean([r["playable_at_tempo"] == "yes" for r in L])), 2),
                   "playable_no": round(float(np.mean([r["playable_at_tempo"] == "no" for r in L])), 2),
                   "impossible_spots_per_passage": round(float(np.mean([sum(p["severity"] == "impossible" for p in r["problem_spots"]) for r in L])), 2),
                   "difficulty": {d: sum(r["difficulty"] == d for r in L) for d in ("beginner", "intermediate", "advanced", "beyond_advanced")}}
    # paired differences against B2 / the old default on the same songs
    key = {(r["system"], r["song"]): r["playability_score"] for r in first}
    pairs = {}
    for s in by:
        for ref in ("midi_b2", "midi", "control_gaps"):
            d = [key[(s, song)] - key[(ref, song)] for (ss, song) in key if ss == s and (ref, song) in key]
            if s != ref and d:
                pairs[f"{s} - {ref}"] = {"n": len(d), "mean": round(float(np.mean(d)), 2),
                                         "se": round(float(np.std(d, ddof=1) / np.sqrt(len(d))), 2) if len(d) > 1 else None}
    # test-retest
    orig = {(r["system"], r["song"]): r for r in first}
    rt = [(orig[(r["system"], r["song"])], r) for r in rs if r["retest"] and (r["system"], r["song"]) in orig]
    retest = {"n": len(rt),
              "score_exact": round(float(np.mean([x["playability_score"] == y["playability_score"] for x, y in rt])), 2) if rt else None,
              "score_within1": round(float(np.mean([abs(x["playability_score"] - y["playability_score"]) <= 1 for x, y in rt])), 2) if rt else None,
              "verdict_same": round(float(np.mean([x["playable_at_tempo"] == y["playable_at_tempo"] for x, y in rt])), 2) if rt else None}
    tok = [r["usage"] for r in rs if "usage" in r]
    cost = sum(u["in"] for u in tok) * 4e-6 * .5 + sum(u["out"] for u in tok) * 20e-6 * .5
    out = {"model": MODEL, "systems": summ, "paired": pairs, "retest": retest,
           "errors": sum("error" in r for r in load(res_path(a.items))), "batch_cost_usd": round(cost, 2)}
    json.dump(out, open(a.items.replace(".jsonl", ".report.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tabs", nargs="+", default=[])
    b.add_argument("--gaps", type=int, default=30)
    b.add_argument("--retest", type=float, default=0.15)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    for name in ("pilot", "submit", "collect", "report"):
        p = sub.add_parser(name)
        p.add_argument("--items", required=True)
        p.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    {"build": build, "pilot": pilot, "submit": submit, "collect": collect, "report": report}[a.cmd](a)
