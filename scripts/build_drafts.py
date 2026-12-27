"""Rule-based drafts (B2: melody + bass + Fretwork shapes, optimal fingering) for every window, used by the
draft-refinement Stage 1 (`--p_draft`). GAPS drafts are built from the tab's own pitches (the "piano" there is the
guitar content), POP909 drafts from the piano notes, exactly as at inference. -> data/processed/drafts_<name>.pkl"""
import pickle
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, ".")
from p2g.baselines import arrange  # noqa: E402
from p2g.splits import DATA  # noqa: E402
from p2g.tokenizer import tab_pitch_notes  # noqa: E402


def _draft(x):
    try:
        if "tab" in x:  # GAPS window
            t = x["tab"]
            xx = {"content": x["content"], "notes": tab_pitch_notes(t), "bars": t.bars, "tempo": t.tempo}
        else:
            xx = x
        return (x["id"], x["i0"]), arrange(xx, use_shapes=True)
    except Exception as e:  # noqa: BLE001
        return (x["id"], x["i0"]), repr(e)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["gaps", "gaps_stride1", "pop909"]:
        t0 = time.time()
        data = pickle.load(open(f"{DATA}/processed/{name}.pkl", "rb"))
        with get_context("fork").Pool(28) as p:
            res = p.map(_draft, data, chunksize=16)
        ok = {k: v for k, v in res if not isinstance(v, str)}
        bad = [v for _, v in res if isinstance(v, str)]
        pickle.dump(ok, open(f"{DATA}/processed/drafts_{name}.pkl", "wb"))
        print(name, len(ok), "drafts,", len(bad), "failed", bad[:3], f"{time.time() - t0:.0f}s", flush=True)
