"""Train the learned piano melody extractor (p2g/melody_model.py) on POP909 train songs (labels: human MELODY
track), pick epoch/threshold on dev, report note-level F1 on test vs the skyline used by E.
-> runs/melody_ext/best.pt, results/melody_extractor.json (v1: defaults);
v2: --feat 2 --d 384 --layers 6 --train_stride 1 --lams 0,0.25,0.5,1 --name melody_ext2"""
import argparse
import json
import os
import random
import sys
from multiprocessing import get_context

import numpy as np
import torch

sys.path.insert(0, ".")
from p2g.content import skyline  # noqa: E402
from p2g.data import NB, window_notes  # noqa: E402
from p2g.melody_model import MelodyNet, batch, decode, featurize  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.score import PNote, slice_bars, snap  # noqa: E402
from p2g.splits import pop909_items  # noqa: E402


def transcription_noise(notes, mel, rng, p_drop=0.15, p_ghost=0.25, jitter=0.05):
    """Basic-Pitch-like corruption of clean piano notes (12-13 diagnosis on POP909 renders: note F1 .69 at 50 ms,
    +25-35 % notes, mostly harmonic ghosts at +12 / +19 / -12 and short fragments; onset spread ~50 ms ~ .08 quarter at
    100 bpm). Returns (noisy notes, set of (onset, pitch) that are melody). Ghosts are never melody."""
    out, lab = [], set()
    for n in notes:
        if rng.random() < p_drop:
            continue
        on = snap(max(0.0, n.onset + rng.gauss(0.0, jitter)))
        dur = max(0.0625, snap(n.dur * rng.uniform(0.5, 1.2)))
        out.append(PNote(on, dur, n.pitch))
        if (n.onset, n.pitch) in mel:
            lab.add((on, n.pitch))
        if rng.random() < p_ghost:
            g = n.pitch + rng.choice([12, 19, -12, 24, 7])
            if 21 <= g <= 108:
                out.append(PNote(on, max(0.0625, snap(dur * rng.uniform(0.2, 0.8))), g))
    seen, uniq = set(), []
    for n in sorted(out, key=lambda n: (n.onset, n.pitch)):
        if (n.onset, n.pitch) not in seen:
            seen.add((n.onset, n.pitch))
            uniq.append(n)
    return uniq, lab


def bp_windows(split, sid, ps, entry, stride, feat, W, max_notes):
    """Real Basic Pitch transcription of the rendered song (oracle tempo) -> windows; a transcribed note is melody
    if a human melody note has the same pitch and an onset within 1/8 beat (greedy one-to-one)."""
    spq = 60.0 / ps.tempo
    tn = [PNote(snap(a / spq), max(snap((b - a) / spq), 1 / 12), int(p)) for a, b, p, _ in entry["notes"]]
    out = []
    for i0 in range(0, len(ps.bars) - W + 1, stride):
        notes = window_notes(tn, ps.bars, i0, i0 + W)
        hm = window_notes(ps.melody_track, ps.bars, i0, i0 + W)
        if len(notes) < 8 or not hm:
            continue
        bars = slice_bars(ps.bars, i0, i0 + W)
        ns, f = featurize(notes, bars, feat, max_notes)
        byp, used, mel = {}, set(), set()
        for j, h in enumerate(hm):
            byp.setdefault(h.pitch, []).append(j)
        for n in ns:
            for j in byp.get(n.pitch, []):
                if j not in used and abs(hm[j].onset - n.onset) <= 0.125:
                    used.add(j)
                    mel.add((n.onset, n.pitch))
                    break
        out.append({"split": split + "_bp" if split == "dev" else split, "id": sid, "ns": ns, "f": f,
                    "y": [int((n.onset, n.pitch) in mel) for n in ns], "mel": mel, "notes": notes})
    return out


def song_windows(item):
    split, (sid, mid, csv), stride, feat, W, max_notes, n_aug, bp = item
    ps = parse_pop909(mid, csv)
    out = []
    if bp is not None and split != "test":
        out += bp_windows(split, sid, ps, bp, stride, feat, W, max_notes)
    for i0 in range(0, len(ps.bars) - W + 1, stride):
        notes = window_notes(ps.notes, ps.bars, i0, i0 + W)
        if len(notes) < 8:
            continue
        bars = slice_bars(ps.bars, i0, i0 + W)
        mel = {(m.onset, m.pitch) for m in window_notes(ps.melody_track, ps.bars, i0, i0 + W)}
        ns, f = featurize(notes, bars, feat, max_notes)
        out.append({"split": split, "id": sid, "ns": ns, "f": f, "y": [int((n.onset, n.pitch) in mel) for n in ns],
                    "mel": mel, "notes": notes})
        if n_aug and split != "test":
            rng = random.Random(hash((sid, i0)) & 0xffffffff)
            for _ in range(n_aug if split == "train" else 1):
                nn, ml = transcription_noise(notes, mel, rng)
                if len(nn) < 8:
                    continue
                ns2, f2 = featurize(nn, bars, feat, max_notes)
                out.append({"split": split + "_noisy" if split == "dev" else split, "id": sid, "ns": ns2, "f": f2,
                            "y": [int((n.onset, n.pitch) in ml) for n in ns2], "mel": ml, "notes": nn})
    return out


def f1(pairs):
    tp = sum(len(a & b) for a, b in pairs)
    fp = sum(len(a - b) for a, b in pairs)
    fn = sum(len(b - a) for a, b in pairs)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


@torch.no_grad()
def predict(net, data, dev, bs=128):
    net.eval()
    probs = []
    for i in range(0, len(data), bs):
        ch = data[i:i + bs]
        x, pad = batch([w["f"] for w in ch], dev)
        p = torch.sigmoid(net(x, pad)).float().cpu().numpy()
        probs += [p[j, :len(w["ns"])] for j, w in enumerate(ch)]
    net.train()
    return probs


def eval_f1(data, probs, thr, lam=0.0):
    return f1([({(n.onset, n.pitch) for n in decode(w["ns"], p, thr, lam)}, w["mel"]) for w, p in zip(data, probs)])


ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--feat", type=int, default=1)
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--train_stride", type=int, default=2)
ap.add_argument("--lams", default="0", help="Viterbi leap penalties tried on dev after training (0 = greedy)")
ap.add_argument("--name", default="melody_ext")
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--ctx_bars", type=int, default=NB, help="window length in bars (context); test windows do not overlap")
ap.add_argument("--max_notes", type=int, default=384)
ap.add_argument("--noise_aug", type=int, default=0, help="extra transcription-noise copies per train window; dev gets a "
                                                         "noisy copy and selection uses mean(clean, noisy) dev F1")
ap.add_argument("--bp_data", default=None, help="data/processed/bp_pop909.pkl: add real-transcription windows "
                                                "(train) and select on mean(clean dev, transcribed dev)")
ap.add_argument("--init", default=None, help="start from this extractor checkpoint (fine-tune)")
args = ap.parse_args()
OUT = f"runs/{args.name}"
RES = "results/melody_extractor.json" if args.name == "melody_ext" else f"results/{args.name}.json"
dev = "cuda"
W = args.ctx_bars
import pickle  # noqa: E402
BP = pickle.load(open(args.bp_data, "rb")) if args.bp_data else {}
items = [(s, it, args.train_stride if s == "train" else W, args.feat, W, args.max_notes, args.noise_aug, BP.get(it[0]))
         for s in ("train", "dev", "test")
         for it in pop909_items(s)]
with get_context("fork").Pool(28) as p:
    wins = [w for ws in p.map(song_windows, items, chunksize=4) for w in ws]
data = {s: [w for w in wins if w["split"] == s] for s in ("train", "dev", "dev_noisy", "dev_bp", "test")}
ALT = "dev_bp" if data["dev_bp"] else "dev_noisy"
print({s: len(v) for s, v in data.items()}, "melody share", np.mean([y for w in data["train"] for y in w["y"]]),
      flush=True)

torch.manual_seed(0)
rng = random.Random(0)
cfg = {"d": args.d, "layers": args.layers, "feat": args.feat, "dropout": args.dropout, "max_notes": args.max_notes}
net = MelodyNet(**cfg).to(dev)
if args.init:
    ck0 = torch.load(args.init, weights_only=False)
    assert all(ck0["cfg"].get(k, cfg[k]) == cfg[k] for k in cfg), (ck0["cfg"], cfg)
    net.load_state_dict(ck0["model"])
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
os.makedirs(OUT, exist_ok=True)
best = (-1, 0.5)
for ep in range(args.epochs):
    rng.shuffle(data["train"])
    tot = 0.0
    for i in range(0, len(data["train"]), args.bs):
        ch = data["train"][i:i + args.bs]
        feats = []
        for w in ch:  # random transposition (labels are pitch-invariant)
            k = rng.randint(-5, 6)
            feats.append({**w["f"], "pitch": [int(np.clip(v + k, 0, 127)) for v in w["f"]["pitch"]]})
        x, pad = batch(feats, dev)
        y = torch.zeros(pad.shape, device=dev)
        for j, w in enumerate(ch):
            y[j, :len(w["y"])] = torch.tensor(w["y"], dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = net(x, pad)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, reduction="none")
                * (~pad)).sum() / (~pad).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    probs = predict(net, data["dev"], dev)
    scores = {thr: eval_f1(data["dev"], probs, thr)[0] for thr in (0.3, 0.4, 0.5, 0.6, 0.7)}
    noisy = ""
    if data[ALT]:
        pn = predict(net, data[ALT], dev)
        sn = {thr: eval_f1(data[ALT], pn, thr)[0] for thr in (0.1, 0.2) + tuple(scores)}
        noisy = f" {ALT} {max(sn.values()):.4f} @thr {max(sn, key=sn.get)}"
        scores.update({t: scores.get(t, eval_f1(data["dev"], probs, t)[0]) for t in sn})
        scores = {t: (scores[t] + sn[t]) / 2 for t in scores}
    thr = max(scores, key=scores.get)
    print(f"epoch {ep} loss {tot / (len(data['train']) / args.bs):.4f} dev F1 {scores[thr]:.4f} @thr {thr}{noisy}",
          flush=True)
    if scores[thr] > best[0]:
        best = (scores[thr], thr)
        torch.save({"model": net.state_dict(), "cfg": cfg, "thr": thr, "epoch": ep}, f"{OUT}/best.pt")

ck = torch.load(f"{OUT}/best.pt", weights_only=False)
net.load_state_dict(ck["model"])
# leap penalty (Viterbi decoding) and threshold, chosen on dev
probs_dev = predict(net, data["dev"], dev)
THRS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6) if data[ALT] else (0.3, 0.4, 0.5, 0.6)
grid = {(thr, lam): eval_f1(data["dev"], probs_dev, thr, lam)[0] for lam in map(float, args.lams.split(","))
        for thr in THRS}
if data[ALT]:  # robust choice: mean of clean and transcribed / noisy dev
    probs_alt = predict(net, data[ALT], dev)
    grid = {k: (v + eval_f1(data[ALT], probs_alt, *k)[0]) / 2 for k, v in grid.items()}
(ck["thr"], ck["lam"]), dev_best = max(grid.items(), key=lambda kv: kv[1])
print("dev grid", {f"{k[0]}/{k[1]}": round(v, 4) for k, v in grid.items()}, flush=True)
torch.save(ck, f"{OUT}/best.pt")
probs = predict(net, data["test"], dev)
lf, lp, lr_ = eval_f1(data["test"], probs, ck["thr"], ck["lam"])
# MIDI-BERT-Piano metric: per-note melody vs non-melody accuracy over all notes of the (non-overlapping) test windows
_ok = _n = 0
for w, p in zip(data["test"], probs):
    pm = {(n.onset, n.pitch) for n in decode(w["ns"], p, ck["thr"], ck["lam"])}
    keys = {(n.onset, n.pitch) for n in w["notes"]}
    _ok += sum((k in pm) == (k in w["mel"]) for k in keys)
    _n += len(keys)
note_acc = _ok / max(_n, 1)
sf, sp, sr = f1([({(m.onset, m.pitch) for m in skyline(w["notes"])}, w["mel"]) for w in data["test"]])
out = {"test_windows": len(data["test"]), "cfg": cfg, "thr": ck["thr"], "lam": ck["lam"], "epoch": ck["epoch"],
       "dev_F1": round(dev_best, 4),
       "learned": {"F1": round(lf, 4), "P": round(lp, 4), "R": round(lr_, 4), "note_acc": round(note_acc, 4)},
       "skyline": {"F1": round(sf, 4), "P": round(sp, 4), "R": round(sr, 4)}}
print(json.dumps(out, indent=1))
json.dump(out, open(RES, "w"), indent=1)
