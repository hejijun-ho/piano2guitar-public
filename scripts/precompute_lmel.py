"""Learned-extractor melody for every window of GAPS (tab notes) and POP909 (piano notes)
-> data/processed/lmel_{name}{suffix}.pkl : {(id, i0): [PNote]} (used by --p_tmel in Stage 1 and --p_lmel in GRPO).
usage: precompute_lmel.py [ckpt] [thr|-] [suffix] [names,comma,separated]; read back with env P2G_LMEL=<suffix>."""
import os
import pickle
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from p2g.melody_model import MelodyExtractor, batch, decode, featurize  # noqa: E402
from p2g.splits import DATA  # noqa: E402
from p2g.tokenizer import tab_pitch_notes  # noqa: E402

import torch  # noqa: E402


FEAT, MAXN = 1, None


def feat(x):  # must use the extractor's own feature set / max_notes (ext4n+ use feat=2)
    kw = {"feat": FEAT} if MAXN is None else {"feat": FEAT, "max_notes": MAXN}
    if "tab" in x:
        return featurize(tab_pitch_notes(x["tab"]), x["tab"].bars, **kw)
    return featurize(x["notes"], x["bars"], **kw)


mx = MelodyExtractor(sys.argv[1] if len(sys.argv) > 1 else "runs/melody_ext/best.pt")
if len(sys.argv) > 2 and sys.argv[2] != "-":
    mx.thr = float(sys.argv[2])
FEAT, MAXN = mx.feat, mx.max_notes
SUF = sys.argv[3] if len(sys.argv) > 3 else ""
NAMES = sys.argv[4].split(",") if len(sys.argv) > 4 else ("gaps", "gaps_stride1", "pop909")
for name in NAMES:
    data = pickle.load(open(f"{DATA}/processed/{name}.pkl", "rb"))
    with get_context("fork").Pool(28) as p:
        feats = p.map(feat, data, chunksize=64)
    out, dens = {}, []
    with torch.no_grad():
        for i in range(0, len(data), 256):
            ch = feats[i:i + 256]
            x, pad = batch([f for _, f in ch], mx.device)
            pr = torch.sigmoid(mx.net(x, pad)).float().cpu().numpy()
            for j, (ns, _) in enumerate(ch):
                m = decode(ns, pr[j, :len(ns)], mx.thr)
                xx = data[i + j]
                out[(xx["id"], xx["i0"])] = m
                sky = xx["content"].melody
                dens.append((len(m), len(sky)))
    d = np.array(dens)
    print(name, len(out), "learned/skyline melody notes", round(d[:, 0].sum() / d[:, 1].sum(), 3), flush=True)
    pickle.dump(out, open(f"{DATA}/processed/lmel_{name}{SUF}.pkl", "wb"))
