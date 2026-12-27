"""Generate + score helpers shared by Stage-1 model selection, GRPO and experiments."""
from __future__ import annotations

import os
import pickle
from multiprocessing import get_context

import torch

from .evaluate import aggregate, sample_meta, score_one
from .generate import constraint_for, generate, melody_lock
from .model import Arranger, ModelConfig
from .rewards.total import RewardConfig
from .splits import DATA
from .tokenizer import Tokenizer

_POOL = None
_TOK = None
USE_DRAFT = False  # draft-refinement models: put the rule-based draft (x["draft"]) into every prompt


def set_draft(on: bool):
    global USE_DRAFT
    USE_DRAFT = bool(on)


USE_TEX = False  # texture-conditioned models: ask for the full (unsimplified) texture unless a beginner level is set


def set_tex(on: bool):
    global USE_TEX
    USE_TEX = bool(on)


def prompt_cond(cond: dict) -> dict:
    if USE_TEX and "tex" not in cond and cond.get("diff") != "beg":
        return {**cond, "tex": "full"}
    return cond


def pool():
    global _POOL
    if _POOL is None:
        _POOL = get_context("fork").Pool(min(28, os.cpu_count() or 4))
    return _POOL


def _score(args):
    global _TOK
    if _TOK is None:
        _TOK = Tokenizer()
    x, ids, cond, cfg = args
    return score_one(_TOK, x, ids, cond, cfg)


def score_many(items, cfg: RewardConfig = RewardConfig()):
    """items: list of (sample, gen_ids, cond)."""
    return pool().map(_score, [(x, ids, c, cfg) for x, ids, c in items], chunksize=4)


def prompt_for(tok: Tokenizer, x, cond, ctx_tab=None, rep_tab=None):
    content = x["prompt_content"] if x.get("prompt_content") is not None else sample_meta(x)[0]
    return tok.encode_prompt(content, prompt_cond(cond), ctx_tab, rep_tab, x.get("draft") if USE_DRAFT else None)


@torch.no_grad()
def run(model, tok, samples, conds, mode="grammar", G=1, temperature=1.0, top_p=1.0, greedy=False, bs=64,
        cfg: RewardConfig = RewardConfig(), lock: bool = False):
    """Returns (rows, groups) with G generations per (sample, cond). lock: melody lock in decoding."""
    model.eval()
    jobs = [(x, c) for x, c in zip(samples, conds) for _ in range(G)]
    gens = []
    for i in range(0, len(jobs), bs):
        chunk = jobs[i:i + bs]
        prompts = [prompt_for(tok, x, c) for x, c in chunk]
        cons = [constraint_for(tok, sample_meta(x)[1], c, mode,
                               melody_lock(sample_meta(x)[1], sample_meta(x)[0].melody) if lock else None)
                for x, c in chunk] if mode != "none" else None
        gens += generate(model, tok, prompts, cons, temperature=temperature, top_p=top_p, greedy=greedy)
    rows = score_many([(x, g, c) for (x, c), g in zip(jobs, gens)], cfg)
    groups = [list(range(i * G, (i + 1) * G)) for i in range(len(samples))] if G > 1 else None
    return rows, groups, gens


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = Arranger(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    set_draft(ck.get("draft", ck.get("args", {}).get("p_draft", 0) > 0))
    set_tex(ck.get("tex", ck.get("args", {}).get("tex_cond", 0) > 0))
    return model.to(device), ck


def load_split(name: str, split: str):
    data = pickle.load(open(f"{DATA}/processed/{name}.pkl", "rb"))
    out = [x for x in data if x["split"] == split]
    import os
    lp = f"{DATA}/processed/lmel_{name}{os.environ.get('P2G_LMEL', '')}.pkl"  # P2G_LMEL=_5bp08 etc.
    if os.environ.get("P2G_LMEL") and not os.path.exists(lp):
        raise FileNotFoundError(f"P2G_LMEL set but {lp} is missing")
    if os.path.exists(lp):  # learned-extractor melody per window (scripts/precompute_lmel.py)
        lm = pickle.load(open(lp, "rb"))
        for x in out:
            if (x["id"], x["i0"]) in lm:
                x["lmel"] = lm[(x["id"], x["i0"])]
    cp = f"{DATA}/processed/lchord_{name}.pkl"
    if os.path.exists(cp):  # learned-recogniser chords per window (scripts/precompute_lchord.py)
        lc = pickle.load(open(cp, "rb"))
        for x in out:
            if (x["id"], x["i0"]) in lc:
                x["lchord"] = lc[(x["id"], x["i0"])]
    rlev = os.environ.get("P2G_REDUCE")
    if rlev:  # reduced-piano prompts (scripts/precompute_reduce.py): x["red"] = {content, lmel, lchord}
        rp = f"{DATA}/processed/reduce_{rlev}_{name}.pkl"
        rd = pickle.load(open(rp, "rb"))
        for x in out:
            if (x["id"], x["i0"]) in rd:
                x["red"] = rd[(x["id"], x["i0"])]
    dp = f"{DATA}/processed/drafts_{name}.pkl"
    if os.path.exists(dp):  # rule-based drafts (scripts/build_drafts.py)
        drafts = pickle.load(open(dp, "rb"))
        for x in out:
            d = drafts.get((x["id"], x["i0"]))
            if d is not None:
                x["draft"] = d
    return out


def summarize(rows, groups=None):
    return aggregate(rows, groups)
