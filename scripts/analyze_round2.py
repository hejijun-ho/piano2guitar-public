"""Round-2 listening-test analysis: MOS +- 95 % CI per system, paired within-rater differences, favourites.

  python scripts/analyze_round2.py responses.jsonl key_round2.json [--first N] [--min_minutes M]

The ratings map to the report's criteria: melody_clear = Faithfulness, harmony_good = Harmonicity,
natural_guitar = Naturalness, overall = Overall musicality. CI = 1.96 * sd / sqrt(n) (sd with ddof 1).
"""
import argparse, json, math
from collections import defaultdict

CRIT = [("melody_clear", "Faith"), ("harmony_good", "Harm"), ("natural_guitar", "Nat"), ("overall", "Overall")]


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("responses")
    ap.add_argument("key")
    ap.add_argument("--first", type=int, default=0, help="use only the first N responses")
    ap.add_argument("--min_minutes", type=float, default=0.0, help="drop raters faster than this")
    a = ap.parse_args()
    rs = [json.loads(l) for l in open(a.responses) if l.strip()]
    if a.first:
        rs = rs[: a.first]
    rs = [r for r in rs if r.get("minutes", 1e9) >= a.min_minutes]
    clips = json.load(open(a.key))["clips"]
    print(f"raters: {len(rs)}  minutes: {[round(r['minutes'], 1) for r in rs]}")

    per_sys = defaultdict(lambda: defaultdict(list))   # sys -> crit -> ratings
    cell = defaultdict(dict)                            # (rater, sid) -> sys -> overall
    cell_c = defaultdict(dict)                          # (rater, sid) -> sys -> {crit: v}
    for i, r in enumerate(rs):
        for m in r["mos"]:
            c = clips.get(m["clip"])
            if c is None or c.get("role") != "mos":
                continue
            s = c["system"]
            for k, _ in CRIT:
                if k in m:
                    per_sys[s][k].append(m[k])
            cell[(i, c["sid"])][s] = m.get("overall")
            cell_c[(i, c["sid"])][s] = m
    print("\nMOS (mean +- 95% CI, n)")
    order = sorted(per_sys, key=lambda s: -ci(per_sys[s]["overall"])[0])
    for s in order:
        row = "  ".join("{}: {:.2f} +- {:.2f}".format(lab, *ci(per_sys[s][k])[:2]) for k, lab in CRIT)
        print(f"  {s:12s} {row}  (n={len(per_sys[s]['overall'])})")

    fav = defaultdict(int)
    for r in rs:
        for p in r.get("preferred", []):
            c = clips.get(p.get("clip")) if isinstance(p, dict) else clips.get(p)
            if c:
                fav[c["system"]] += 1
    print("\nfavourite:", dict(fav))

    def paired(x, y, crit="overall"):
        d = [cell_c[k][x][crit] - cell_c[k][y][crit] for k in cell_c if x in cell_c[k] and y in cell_c[k]]
        if not d:
            return
        m, h, n = ci(d)
        w = sum(v > 0 for v in d); t = sum(v == 0 for v in d); l = sum(v < 0 for v in d)
        print(f"  {x} - {y} [{crit}]: {m:+.2f} +- {h:.2f}  (n={n}, W/T/L {w}/{t}/{l})")

    print("\npaired differences")
    for x, y in [("ours_new", "ours_old"), ("ours_new", "b2"), ("ours_old", "b2"), ("ours_lisv", "ours_new")]:
        paired(x, y)
    paired("ours_lisv", "ours_new", "natural_guitar")
    print("\nper-rater overall means")
    for i, r in enumerate(rs):
        mm = defaultdict(list)
        for k in cell:
            if k[0] == i:
                for s, v in cell[k].items():
                    mm[s].append(v)
        print(f"  rater {i} ({r['minutes']:.1f} min):", {s: round(sum(v) / len(v), 2) for s, v in mm.items()})


if __name__ == "__main__":
    main()
