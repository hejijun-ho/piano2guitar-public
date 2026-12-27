"""Blind A/B survey (12-25): does 'simplify the piano first' sound better? Old vs new guitar on the 6 demo choruses.

Input : <clips>/audio/<sid>_r_{piano_full,g_old,g_red_beg}.mp3 and clips_reduce.json
        from report/talk/build_reduce_clips.py (chorus, 8 bars, steady tempo).
          g_old     = tmeldq5_llc (objective-best) on the original piano
          g_red_beg = red_beg (trained on the 'beg'-simplified piano) on the simplified piano
Output: <out>/site/manifest.json + audio/<opaque id>.mp3 (served), <out>/private/key_fe.json (which side is which).
Per song: reference = original piano; one A/B pair (side randomised, seed below); two questions
(recognisable as this chorus? overall nicer?), answer A / same / B. Served by site_fe/app.js (texts from manifest).
    python listening_test/build_red_survey.py && FEDIR=red_build bash listening_test/deploy_fe.sh
"""
import argparse
import json
import os
import random
import shutil
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="report/talk/talk_demo")
ap.add_argument("--out", default="listening_test/red_build")
ap.add_argument("--seed", type=int, default=1226)
args = ap.parse_args()
NAMES = {330: "小幸運", 210: "勇氣", 220: "十年", 520: "曹操", 640: "甜蜜蜜", 170: "光年之外"}
src = os.path.join(args.clips, "audio")
meta = json.load(open(os.path.join(args.clips, "clips_reduce.json"), encoding="utf-8"))
site, priv = os.path.join(args.out, "site"), os.path.join(args.out, "private")
shutil.rmtree(os.path.join(site, "audio"), ignore_errors=True)
os.makedirs(os.path.join(site, "audio"), exist_ok=True)
os.makedirs(priv, exist_ok=True)
rng = random.Random(args.seed)
clips, songs, pairs_key = {}, [], {}


def put(sid, name):
    cid = uuid.UUID(int=rng.getrandbits(128)).hex[:12]
    shutil.copy(os.path.join(src, f"{sid:03d}_r_{name}.mp3"), os.path.join(site, "audio", cid + ".mp3"))
    clips[cid] = {"sid": sid, "version": name}
    return cid


order = [e["sid"] for e in meta["songs"]]
rng.shuffle(order)
for sid in order:
    old, new = put(sid, "g_old"), put(sid, "g_red_beg")
    a, b = (old, new) if rng.random() < 0.5 else (new, old)
    pid = f"{sid}_red"
    songs.append({"sid": sid, "title": NAMES[sid], "refs": [{"id": put(sid, "piano_full"), "label": "鋼琴・原曲副歌"}],
                  "pairs": [{"pid": pid, "label": "兩個吉他版", "A": a, "B": b}]})
    pairs_key[pid] = {"A": clips[a]["version"], "B": clips[b]["version"]}
manifest = {
    "survey": "red_v1", "store": "p2g_red_v1", "title": "鋼琴副歌 → 吉他版 試聽問卷",
    "intro": ["每首歌先聽一段鋼琴原曲副歌，再聽兩個由不同方法自動編出來的吉他版（A、B 順序隨機）。",
              "每首兩題，選 A、B 或差不多。A、B 都要播放過才能作答。",
              "共 6 首，約 6–8 分鐘；備註可不填，進度會自動保存。"],
    "questions": [["recog", "哪一個比較聽得出是這首歌的副歌？"], ["overall", "哪一個整體比較好聽？"]],
    "songs": songs}
json.dump(manifest, open(os.path.join(site, "manifest.json"), "w"), ensure_ascii=False, indent=1)
json.dump({"clips": clips, "pairs": pairs_key, "scores": meta}, open(os.path.join(priv, "key_fe.json"), "w"),
          ensure_ascii=False, indent=1)
print(f"{len(clips)} clips, {len(songs)} pairs -> {site}")
