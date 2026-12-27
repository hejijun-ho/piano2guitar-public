"""Deterministic splits. POP909-CL: test = id%10==0, dev = id%10==5, rest = GRPO train.
GAPS: metadata test split kept as test; 20 train pieces (every 14th) held out as val; unsplit pieces join train."""
from __future__ import annotations

import os

import pandas as pd

DATA = os.environ.get("P2G_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))  # repo/data


def pop909_split(song_id: int) -> str:
    return "test" if song_id % 10 == 0 else "dev" if song_id % 10 == 5 else "train"


def pop909_items(split: str | None = None):
    d = f"{DATA}/POP909-CL/zip_extract/POP909_processed"
    for f in sorted(os.listdir(d)):
        if not f.endswith(".mid"):
            continue
        sid = int(f[:3])
        csv = f"{DATA}/POP909-CL/POP909_chord_labels/{f[:3]}.csv"
        if split is None or pop909_split(sid) == split:
            yield sid, f"{d}/{f}", csv if os.path.exists(csv) else None


def gaps_items():
    m = pd.read_csv(f"{DATA}/GAPS/gaps_metadata_with_splits.csv")
    rows = []
    k = 0
    for _, r in m.iterrows():
        split = r["split"] if isinstance(r["split"], str) else "train"
        if split == "train":
            if k % 14 == 0:
                split = "val"
            k += 1
        tempo = float(r["tempo"]) if r["tempo"] == r["tempo"] else 100.0
        rows.append((r["id"], f"{DATA}/GAPS/musicxml/{r['id']}.xml", split, min(max(tempo, 40.0), 200.0)))
    return rows
