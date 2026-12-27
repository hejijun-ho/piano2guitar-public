"""Build the offline audio demo for the report (report/demo/index.html + audio/), one section per claim.

Inputs: the round-1 key and audio, the round-2 key and audio, and the compare_ckpts clips and results.
    python report/build_demo.py --r1_key listening_test/private/key.json --r1_audio listening_test/site/audio \
        --r2_key ls_round2/private/key_round2.json --r2_audio ls_round2/site/audio \
        --cmp_json results/compare_ckpts.json --cmp_clips ls_round2/demo_clips
"""
import argparse
import html
import json
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--r1_key", required=True)
ap.add_argument("--r1_audio", required=True)
ap.add_argument("--r2_key", required=True)
ap.add_argument("--r2_audio", required=True)
ap.add_argument("--cmp_json", required=True)
ap.add_argument("--cmp_clips", required=True)
ap.add_argument("--out", default="report/demo")
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)

r1 = json.load(open(args.r1_key))["clips"]
r2 = json.load(open(args.r2_key))["clips"]
cmp = json.load(open(args.cmp_json))


def r1_clip(sid, role, system):
    for c, v in r1.items():
        if v["sid"] == sid and v["role"] == role and v["system"] == system:
            return os.path.join(args.r1_audio, c + ".mp3")
    return None


def r2_clip(sid, system):
    for c, v in r2.items():
        if v["sid"] == sid and v["system"] == system:
            return os.path.join(args.r2_audio, c + ".mp3")
    return None


def cmp_clip(sid, ck):
    p = os.path.join(args.cmp_clips, f"{sid:03d}_{ck}.mp3")
    return p if os.path.exists(p) else None


def player(src, name):
    if not src or not os.path.exists(src):
        return "<td class='na'>—</td>"
    shutil.copy(src, os.path.join(args.out, "audio", name + ".mp3"))
    return f"<td><audio controls preload='none' src='audio/{name}.mp3'></audio></td>"


def table(title, claim, cols, rows):
    """cols: [(header, fn(sid) -> path)], rows: [(sid, label)]."""
    h = [f"<section><h2>{html.escape(title)}</h2><p class='claim'>{claim}</p><table><tr><th>Song</th>"]
    h += [f"<th>{html.escape(c)}</th>" for c, _ in cols] + ["</tr>"]
    for sid, label in rows:
        h.append(f"<tr><td>{html.escape(label)}</td>")
        h += [player(fn(sid), f"{title.split()[0]}_{sid:03d}_{i}") for i, (_, fn) in enumerate(cols)]
        h.append("</tr>")
    return "".join(h) + "</table></section>"


def feats(ck, sid):
    s = cmp["systems"].get(ck, {}).get("songs", {}).get(str(sid))
    return f"{s['n']} notes, top-melody F1 {s['top_f1']:.2f}" if s else ""


mos = sorted({v["sid"] for v in r1.values() if v["role"] == "mos" and v["system"] != "catch"})
diff = sorted({v["sid"] for v in r1.values() if v["role"] == "diff"})
audio2 = sorted({v["sid"] for v in r2.values() if v["system"] == "ours_audio_new"})
parts = []
parts.append(table("D1 Ours vs rule baselines", "R1: the learned arranger keeps more of the harmony than the rule "
                   "baselines (chord accuracy .895 vs B2 .818). Round-1 clips, system <code>mlp8k8</code>.",
                   [("Piano", lambda s: r1_clip(s, "mos", "piano")), ("B1 melody+bass", lambda s: r1_clip(s, "mos", "b1")),
                    ("B2 melody+shapes", lambda s: r1_clip(s, "mos", "b2")), ("Ours", lambda s: r1_clip(s, "mos", "ours"))],
                   [(s, f"POP909 #{s}") for s in mos]))
parts.append(table("D2 Difficulty control", "R2: one model, three requested levels (CSR .95 / .84 / .96). "
                   "The fingering changes more than the sound.",
                   [("Piano", lambda s: r1_clip(s, "diff", "piano")), ("Beginner", lambda s: r1_clip(s, "diff", "beg")),
                    ("Intermediate", lambda s: r1_clip(s, "diff", "int")), ("Advanced", lambda s: r1_clip(s, "diff", "adv"))],
                   [(s, f"POP909 #{s}") for s in diff]))
parts.append(table("D4 Audio input", "R5: arranging from the piano recording. Old pipeline (round 1, rated 1.37) vs the "
                   "current one (Basic Pitch + beat repair + learned extractors).",
                   [("Piano", lambda s: r1_clip(s, "mos", "piano")), ("Ours from MIDI (lis3)", lambda s: r2_clip(s, "ours_new")),
                    ("Ours from audio, old pipeline", lambda s: r1_clip(s, "mos", "ours_audio")),
                    ("Ours from audio, current", lambda s: r2_clip(s, "ours_audio_new"))],
                   [(s, f"POP909 #{s}") for s in audio2]))
parts.append(table("D5 Listening test round 1", "R7: listeners preferred B2 (3.86) over B1 (3.31) and Ours (3.06); "
                   "the old audio pipeline scored 1.37. These are the exact rated clips.",
                   [("Piano", lambda s: r1_clip(s, "mos", "piano")), ("B2", lambda s: r1_clip(s, "mos", "b2")),
                    ("B1", lambda s: r1_clip(s, "mos", "b1")), ("Ours", lambda s: r1_clip(s, "mos", "ours")),
                    ("Ours from audio (old)", lambda s: r1_clip(s, "mos", "ours_audio"))],
                   [(s, f"POP909 #{s}") for s in mos]))
cols6 = [("Piano", lambda s: r1_clip(s, "mos", "piano")), ("Old Ours (round 1)", lambda s: r1_clip(s, "mos", "ours"))]
cols6 += [(lab, (lambda ck: lambda s: cmp_clip(s, ck))(ck)) for lab, ck in
          [("Default now", "tmeldq5_llc"), ("Listener reward (lis3)", "llc_lis3"), ("+ voicing (lisv)", "llc_lisv")]
          if ck in cmp["systems"]]
cols6 += [("B2", lambda s: r1_clip(s, "mos", "b2"))]
parts.append(table("D6 Listener-driven reward", "R8: training on round 1's findings (melody on top, source rhythm, "
                   "fewer notes) plus a voicing term. Same passages as round 1.", cols6,
                   [(s, f"POP909 #{s}") for s in mos]))
summ = "".join(f"<tr><td>{lab}</td><td>{v['survey']['n']:.0f}</td><td>{v['survey']['top_f1']:.2f}</td><td>{v['survey']['dbl']:.2f}</td>"
               f"<td>{v['survey']['pred_overall']:.2f}</td></tr>" for lab, ck in
               [("B2", "b2"), ("Default now", "tmeldq5_llc"), ("Listener reward (lis3)", "llc_lis3"),
                ("+ voicing (lisv)", "llc_lisv"), ("voicing only (lisv2)", "llc_lisv2")]
               for v in [cmp["systems"].get(ck)] if v)
parts[-1] = parts[-1].replace("</p><table>", "</p><table class='summ'><tr><th>Mean over these 5 songs</th><th>notes / clip</th>"
                              "<th>top-melody F1</th><th>doublings / quarter</th><th>predicted overall (round-1 fit)</th></tr>"
                              + summ + "</table><table>", 1)
page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>piano2guitar: report demo</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;width:100%;margin:.5em 0 2em}}td,th{{border:1px solid #ddd;padding:6px;text-align:left;vertical-align:middle}}
th{{background:#f4f4f4}}audio{{width:210px}}.claim{{color:#444}}.na{{color:#aaa;text-align:center}}</style></head><body>
<h1>piano2guitar: audio demo for the experiment report</h1>
<p>Each section matches a result in <code>report/report.md</code>. Clips are short excerpts (about 20 s) rendered from
MIDI with FluidSynth and loudness-normalised, so systems differ only in the notes. Works offline.</p>
{''.join(parts)}</body></html>"""
open(os.path.join(args.out, "index.html"), "w").write(page)
print("wrote", args.out, len(os.listdir(os.path.join(args.out, "audio"))), "clips")
