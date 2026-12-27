"""Learned-chord-recogniser chords for every POP909 window -> data/processed/lchord_pop909.pkl : {(id, i0): [chord]}.

Used by --p_lchord in GRPO (prompt chords AND the R_harm reference become the learned chords, "Lc") and by
scripts/arrange.py --chord_ckpt at inference. Chords are recognised per song (the model sees the whole song) and then
cut into the 4-bar windows on the same beat grid as E; beats missing from the song grid fall back to E's chord.
Note: the recogniser was trained on POP909 train labels, so train-split windows get near-label-quality chords.

  python scripts/precompute_lchord.py runs/chord_e200_d384_c256/best.pt
"""
import pickle
import sys

sys.path.insert(0, ".")
from p2g.chord_model import ChordExtractor  # noqa: E402
from p2g.content import beat_grid  # noqa: E402
from p2g.pop909 import parse_pop909  # noqa: E402
from p2g.splits import DATA, pop909_items  # noqa: E402

cx = ChordExtractor(sys.argv[1] if len(sys.argv) > 1 else "runs/chord_e200_d384_c256/best.pt")
data = pickle.load(open(f"{DATA}/processed/pop909.pkl", "rb"))
paths = {}
for split in ("train", "dev", "test"):
    paths.update({sid: (mid, csv) for sid, mid, csv in pop909_items(split)})
song_ch = {}
for sid in sorted({x["id"] for x in data}):
    ps = parse_pop909(*paths[sid])
    song_ch[sid] = (dict(zip([round(b[0], 4) for b in beat_grid(ps.bars)], cx(ps.notes, ps.bars))), ps.bars)
out, miss, nb, diff = {}, 0, 0, 0
for x in data:
    ch, bars = song_ch[x["id"]]
    E = x["content"]
    base = bars[x["i0"]].start
    keys = [round(s0 + base, 4) for s0, _ in E.beats]
    lc = [ch.get(k, c) for k, c in zip(keys, E.chords)]
    miss += sum(k not in ch for k in keys)
    nb += len(keys)
    diff += sum(a != b for a, b in zip(lc, E.chords))
    out[(x["id"], x["i0"])] = lc
print(f"{len(out)} windows, {miss}/{nb} beats fell back to E, {diff / nb:.3f} of beats differ from E", flush=True)
pickle.dump(out, open(f"{DATA}/processed/lchord_pop909.pkl", "wb"))
