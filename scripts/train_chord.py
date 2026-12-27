"""Train the learned piano chord recogniser (p2g/chord_model.py) on POP909 expert chord labels.

  python scripts/train_chord.py --name chord_ext --d 256 --layers 6 --epochs 30

Train split only; model and Viterbi change penalty selected on dev; test reported once, against E's rule-based
template/Viterbi chords on the same beats (song level, and E as the system runs it: per 4-bar window).
Accuracy is per beat over beats with a human chord (not N): root, and full label in E's vocabulary.
"""
import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from bisect import bisect_right

import numpy as np
import torch
import torch.nn.functional as F_

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2g.chord_model import (CTX, ChordNet, beat_features, beat_positions, rotate, song_logprobs,  # noqa: E402
                             viterbi)
from p2g.content import QUAL_NAMES, beat_grid, chord_index, chord_of, extract  # noqa: E402,F401
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import DATA, pop909_items  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="chord_ext")
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--ctx", type=int, default=CTX)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--smooth", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bp_data", default=None, help="data/processed/bp_pop909.pkl: add Basic Pitch transcriptions of the "
                                                "rendered songs (oracle tempo) as extra train songs; select on "
                                                "mean(clean dev, transcribed dev); report both test sets")
ap.add_argument("--init", default=None, help="fine-tune from this chord checkpoint")
args = ap.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
out = f"runs/{args.name}"
os.makedirs(out, exist_ok=True)


def gt_labels(chords, beats):
    t0 = [c[0] for c in chords]
    y = np.zeros(len(beats), np.int64)
    for i, (s, _) in enumerate(beats):
        k = bisect_right(t0, s + 1e-6) - 1
        if k >= 0 and chords[k][1] is not None:
            y[i] = chord_index(chords[k][1], chords[k][2])
    return y


cache = f"{DATA}/processed/chord_songs.pkl"
if os.path.exists(cache):
    songs = pickle.load(open(cache, "rb"))
else:
    songs = {}
    for split in ("train", "dev", "test"):
        for sid, mid, csv in pop909_items(split):
            if csv is None:
                continue
            ps = parse_pop909(mid, csv)
            beats = beat_grid(ps.bars)
            e = extract(ps.notes, ps.bars)
            songs[sid] = {"split": split, "F": beat_features(ps.notes, beats), "bpos": beat_positions(ps.bars)[:len(beats)],
                          "y": gt_labels(ps.chords, beats), "beats": beats, "E_song": np.array(e.chords)}
    pickle.dump(songs, open(cache, "wb"))
if args.bp_data:
    from p2g.score import PNote, snap
    bp = pickle.load(open(args.bp_data, "rb"))
    bcache = f"{DATA}/processed/chord_songs_bp.pkl"
    if os.path.exists(bcache):
        extra = pickle.load(open(bcache, "rb"))
    else:
        extra = {}
        for split in ("train", "dev", "test"):
            for sid, mid, csv in pop909_items(split):
                if csv is None or sid not in bp or sid not in songs:
                    continue
                ps = parse_pop909(mid, csv)
                spq = 60.0 / ps.tempo
                tn = [PNote(snap(a / spq), max(snap((b - a) / spq), 1 / 12), int(p)) for a, b, p, _ in bp[sid]["notes"]]
                beats = songs[sid]["beats"]
                e = extract(tn, ps.bars)
                extra[sid] = {"split": split + "_bp", "F": beat_features(tn, beats), "bpos": songs[sid]["bpos"],
                              "y": songs[sid]["y"], "beats": beats, "E_song": np.array(e.chords)}
        pickle.dump(extra, open(bcache, "wb"))
    songs = {**songs, **{("bp", k): v for k, v in extra.items()}}
by = {s: [v for v in songs.values() if v["split"] == s] for s in ("train", "dev", "test", "train_bp", "dev_bp", "test_bp")}
by["train"] = by["train"] + by["train_bp"]
print({k: len(v) for k, v in by.items()}, "train beats", sum(len(v["y"]) for v in by["train"]), flush=True)


def acc(pred, y):
    m = y > 0
    full = float((pred[m] == y[m]).mean())
    root = float(((pred[m] - 1) // NQ_ == (y[m] - 1) // NQ_).mean() if m.any() else 0)
    return full, root


NQ_ = len(QUAL_NAMES)


def evaluate(model, data, tau=None):
    P, Y = [], []
    for s in data:
        lp = song_logprobs(model, s["F"], s["bpos"])
        P.append(lp.argmax(1) if tau is None else viterbi(lp, tau))
        Y.append(s["y"])
    p, y = np.concatenate(P), np.concatenate(Y)
    p = np.where(p == 0, -1, p)  # predicting N on a labelled beat is wrong for root too
    return acc(p, y)


model = ChordNet(args.d, args.layers, args.heads, args.dropout, args.ctx).cuda()
if args.init:
    model.load_state_dict(torch.load(args.init, weights_only=False)["model"])
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
steps_per_epoch = sum(max(1, 2 * len(s["y"]) // args.ctx) for s in by["train"]) // args.bs
total = args.epochs * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, t / 500) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
best, t0, log = -1, time.time(), open(f"{out}/log.jsonl", "w")
for ep in range(args.epochs):
    model.train()
    crops = []
    for s in by["train"]:
        T = len(s["y"])
        for _ in range(max(1, 2 * T // args.ctx)):
            a = random.randint(0, max(0, T - args.ctx))
            crops.append((s, a))
    random.shuffle(crops)
    tl = []
    for i in range(0, len(crops) - args.bs + 1, args.bs):
        Fb, Pb, Yb, M = [], [], [], []
        for s, a in crops[i:i + args.bs]:
            f, y = rotate(s["F"][a:a + args.ctx], s["y"][a:a + args.ctx], random.randrange(12))
            n = len(y)
            Fb.append(np.pad(f, ((0, args.ctx - n), (0, 0))))
            Pb.append(np.pad(s["bpos"][a:a + args.ctx], (0, args.ctx - n)))
            Yb.append(np.pad(y, (0, args.ctx - n), constant_values=-100))
            M.append(np.arange(args.ctx) >= n)
        Fb, Pb, Yb, M = (torch.from_numpy(np.stack(v)).cuda() for v in (Fb, Pb, Yb, M))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(Fb, Pb, M)
        loss = F_.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), Yb.reshape(-1), ignore_index=-100,
                                label_smoothing=args.smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tl.append(loss.item())
    model.eval()
    full, root = evaluate(model, by["dev"])
    rec = {"epoch": ep, "loss": float(np.mean(tl)), "dev_full": full, "dev_root": root, "t": round(time.time() - t0)}
    if by["dev_bp"]:
        fb, rb = evaluate(model, by["dev_bp"])
        rec.update(dev_bp_full=fb, dev_bp_root=rb)
        full = (full + fb) / 2
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    if full > best:
        best = full
        torch.save({"model": model.state_dict(), "cfg": model.cfg, "epoch": ep}, f"{out}/best.pt")

ck = torch.load(f"{out}/best.pt", weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
taus = {tau: evaluate(model, by["dev"], tau) for tau in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)}
if by["dev_bp"]:
    tb = {tau: evaluate(model, by["dev_bp"], tau) for tau in taus}
    tau = max(taus, key=lambda t: taus[t][0] + tb[t][0])
else:
    tau = max(taus, key=lambda t: taus[t][0])
ck["tau"] = tau
torch.save(ck, f"{out}/best.pt")


def rule_E(data, key):
    p = np.concatenate([np.where(s[key] == 0, -1, s[key]) for s in data])
    return acc(p, np.concatenate([s["y"] for s in data]))


res = {"dev_tau": {str(k): v for k, v in taus.items()}, "tau": tau, "best_epoch": ck["epoch"],
       "dev": {"learned_full_root": evaluate(model, by["dev"], tau), "E_song_full_root": rule_E(by["dev"], "E_song")},
       "test": {"learned_full_root": evaluate(model, by["test"], tau), "E_song_full_root": rule_E(by["test"], "E_song")}}
if by["test_bp"]:
    res["test_bp"] = {"learned_full_root": evaluate(model, by["test_bp"], tau),
                      "E_song_full_root": rule_E(by["test_bp"], "E_song")}
print(json.dumps(res, indent=1))
json.dump(res, open(f"results/{args.name}.json", "w"), indent=1)
