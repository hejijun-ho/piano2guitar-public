"""Reduced-piano prompts for every POP909 window -> data/processed/reduce_<level>_pop909.pkl :
{(id, i0): {"content": E(reduced window), "lmel": learned melody on the reduced window, "lchord": learned chords on the
reduced song}} (p2g/reduce.py). Used by train_grpo.py --p_reduce (prompt from the reduced piano, reward still against
the original piano's content) with P2G_REDUCE=<level>.
  python scripts/precompute_reduce.py beg
"""
import pickle
import sys

sys.path.insert(0, ".")
from p2g.chord_model import ChordExtractor  # noqa: E402
from p2g.content import beat_grid, extract  # noqa: E402
from p2g.data import window_notes  # noqa: E402
from p2g.e2e import device  # noqa: E402
from p2g.melody_model import MelodyExtractor  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.reduce import reduce_notes  # noqa: E402
from p2g.splits import DATA, pop909_items  # noqa: E402

level = sys.argv[1]
mx = MelodyExtractor("runs/melody_ext5bp/best.pt", device=device())
mx.thr = 0.08
cx = ChordExtractor("runs/chord_e200_d384_c256/best.pt", device=device())
data = pickle.load(open(f"{DATA}/processed/pop909.pkl", "rb"))
paths = {}
for split in ("train", "dev", "test"):
    paths.update({sid: (mid, csv) for sid, mid, csv in pop909_items(split)})
by_song = {}
for x in data:
    by_song.setdefault(x["id"], []).append(x)
out = {}
for sid, xs in sorted(by_song.items()):
    ps = parse_pop909(*paths[sid])
    rn = reduce_notes(ps.notes, level, ps.bars)
    ch = dict(zip([round(b[0], 4) for b in beat_grid(ps.bars)], cx(rn, ps.bars)))
    wins = [(window_notes(rn, ps.bars, x["i0"], x["i0"] + len(x["bars"])), x["bars"]) for x in xs]
    mels = mx(wins)
    for x, (wn, bars), m in zip(xs, wins, mels):
        c = extract(wn, bars) if wn else x["content"]
        base = ps.bars[x["i0"]].start
        lc = [ch.get(round(s0 + base, 4), c0) for (s0, _), c0 in zip(c.beats, c.chords)]
        out[(x["id"], x["i0"])] = {"content": c, "lmel": m, "lchord": lc}
print(f"{level}: {len(out)} windows", flush=True)
pickle.dump(out, open(f"{DATA}/processed/reduce_{level}_pop909.pkl", "wb"))
