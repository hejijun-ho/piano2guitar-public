"""Blind A/B survey (12-25): old vs new timing front end on beginner-like playing of the 6 demo choruses.

Input : <clips>/chorus_unsteady/<sid>_{steady,beg,midi_old,midi_new,audio_old,audio_new}.mp3 and clips_unsteady.json
        from report/talk/build_unsteady_clips.py (chorus only, no lead-in).
Output: <out>/site/manifest.json + audio/<opaque id>.mp3 (served), <out>/private/key_fe.json (which side is new).
Per song: two pairs (input = MIDI file, input = recording), A/B side randomised (seed below), two questions each
(recognisable as this chorus? overall better?), 3-way answer A / same / B.
    python listening_test/build_fe_survey.py --clips report/talk/talk_demo --out listening_test/fe_build
"""
import argparse
import json
import os
import random
import shutil
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="report/talk/talk_demo")
ap.add_argument("--out", default="listening_test/fe_build")
ap.add_argument("--seed", type=int, default=1225)
args = ap.parse_args()
NAMES = {330: "小幸運", 210: "勇氣", 220: "十年", 520: "曹操", 640: "甜蜜蜜", 170: "光年之外"}
src = os.path.join(args.clips, "chorus_unsteady")
meta = json.load(open(os.path.join(args.clips, "clips_unsteady.json"), encoding="utf-8"))
site, priv = os.path.join(args.out, "site"), os.path.join(args.out, "private")
shutil.rmtree(os.path.join(site, "audio"), ignore_errors=True)
os.makedirs(os.path.join(site, "audio"), exist_ok=True)
os.makedirs(priv, exist_ok=True)
rng = random.Random(args.seed)
clips, songs = {}, []


def put(sid, name):
    cid = uuid.UUID(int=rng.getrandbits(128)).hex[:12]
    shutil.copy(os.path.join(src, f"{sid:03d}_{name}.mp3"), os.path.join(site, "audio", cid + ".mp3"))
    clips[cid] = {"sid": sid, "version": name}
    return cid


order = [e["sid"] for e in meta["songs"]]
rng.shuffle(order)
pairs_key = {}
for sid in order:
    s = {"sid": sid, "title": NAMES[sid], "steady": put(sid, "steady"), "beg": put(sid, "beg"), "pairs": []}
    for inp, label in (("midi", "輸入是 MIDI 檔"), ("audio", "輸入是錄音")):
        old, new = put(sid, f"{inp}_old"), put(sid, f"{inp}_new")
        a, b = (old, new) if rng.random() < 0.5 else (new, old)
        pid = f"{sid}_{inp}"
        s["pairs"].append({"pid": pid, "label": label, "A": a, "B": b})
        pairs_key[pid] = {"A": clips[a]["version"], "B": clips[b]["version"]}
    songs.append(s)
json.dump({"songs": songs}, open(os.path.join(site, "manifest.json"), "w"), ensure_ascii=False, indent=1)
json.dump({"clips": clips, "pairs": pairs_key, "scores": meta}, open(os.path.join(priv, "key_fe.json"), "w"),
          ensure_ascii=False, indent=1)
print(f"{len(clips)} clips, {sum(len(s['pairs']) for s in songs)} pairs -> {site}")
