"""What accumulates over long GRPO runs before they collapse? Measured on the same dev prompts for a list of checkpoints.

  python scripts/diag_stability.py --ckpts s1=runs/s1_simp_pz/best.pt,p3_1k=runs/p3_lr5e6/step1000.pt,... --n 64

At every sampled position (grammar-constrained sampling, T1, G 2):
  illegal_mass  probability the full-vocabulary softmax puts on tokens the grammar forbids at that step. Sampling
                renormalises over legal tokens, but GRPO's log-probs (scripts/train_grpo.py seq_logprobs) use the full
                vocabulary, so negative-advantage updates can push mass onto tokens that are never sampled and hence
                never penalised.
  lp_full / lp_legal  mean log-prob of the sampled token under the full / grammar-renormalised softmax
  ent_legal     entropy of the renormalised (sampling) distribution
  logit_max, lse  largest logit and log-sum-exp (output-logit growth, Wortsman et al. 2023)
  bf16_gap      |log-prob in bf16 autocast - fp32| on sampled tokens (mean, p99): numerical training/sampling mismatch
Weights: total / embedding (= tied head) norm, max |q.k|/sqrt(hd) over heads, layers and positions (attention-logit
growth).
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2g.evaluate import sample_meta  # noqa: E402
from p2g.generate import constraint_for, generate  # noqa: E402
from p2g.model import apply_rope  # noqa: E402
from p2g.runner import load_model, load_split, prompt_for  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpts", required=True, help="name=path,...")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--G", type=int, default=2)
ap.add_argument("--out", default="results/diag_stability.json")
args = ap.parse_args()

tok = Tokenizer()
dev = random.Random(1).sample(load_split("pop909", "dev"), args.n)


def attn_logit_max(model, ids):
    """max |q.k| / sqrt(hd) over layers, heads and causal positions for one forward pass (fp32)."""
    out = []
    hooks = []
    for b in model.blocks:
        def pre(mod, inp, b=b):
            x = inp[0]
            B, T, D = x.shape
            q, k, _ = b.qkv(b.n1(x)).view(B, T, 3, b.h, b.hd).permute(2, 0, 3, 1, 4)
            c, s = inp[1], inp[2]
            q, k = apply_rope(q, c, s), apply_rope(k, c, s)
            a = (q @ k.transpose(-1, -2)) / b.hd ** 0.5
            a = a.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), 0)
            out.append(a.abs().amax().item())
        hooks.append(b.register_forward_pre_hook(pre))
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    return max(out), out


res = {}
for spec in args.ckpts.split(","):
    name, path = spec.split("=")
    torch.manual_seed(0)
    model, ck = load_model(path)
    model.eval()
    jobs = [x for x in dev for _ in range(args.G)]
    prompts = [prompt_for(tok, x, {}) for x in jobs]
    cons = [constraint_for(tok, sample_meta(x)[1], {}, "grammar") for x in jobs]
    gens, masks = [], []
    for i in range(0, len(jobs), 64):
        g, m = generate(model, tok, prompts[i:i + 64], cons[i:i + 64], max_new=700, return_masks=True)
        gens += g
        masks += m
    st = {k: [] for k in ("illegal_mass", "lp_full", "lp_legal", "ent_legal", "logit_max", "lse", "bf16_gap")}
    amax = []
    for i in range(0, len(jobs), 16):
        seqs = [prompts[j] + gens[j] for j in range(i, min(i + 16, len(jobs)))]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad, dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
        ids = ids.cuda()
        with torch.no_grad():
            lg32 = model(ids[:, :-1]).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg16 = model(ids[:, :-1]).float()
        if i == 0:
            amax.append(attn_logit_max(model, ids[:4, :-1])[0])
        for r, j in enumerate(range(i, min(i + 16, len(jobs)))):
            p0, n = len(prompts[j]), len(gens[j])
            if n == 0:
                continue
            lg = lg32[r, p0 - 1:p0 - 1 + n]
            tgt = ids[r, p0:p0 + n]
            mk = torch.from_numpy(masks[j][:n]).cuda()
            lse = torch.logsumexp(lg, -1)
            lse_legal = torch.logsumexp(lg.masked_fill(~mk, float("-inf")), -1)
            lp = lg.gather(-1, tgt[:, None])[:, 0]
            st["illegal_mass"] += (1 - torch.exp(lse_legal - lse)).tolist()
            st["lp_full"] += (lp - lse).tolist()
            st["lp_legal"] += (lp - lse_legal).tolist()
            pl = torch.softmax(lg.masked_fill(~mk, float("-inf")), -1)
            st["ent_legal"] += (-(pl * torch.log(pl.clamp_min(1e-30))).sum(-1)).tolist()
            st["logit_max"] += lg.amax(-1).tolist()
            st["lse"] += lse.tolist()
            lp16 = torch.log_softmax(lg16[r, p0 - 1:p0 - 1 + n], -1).gather(-1, tgt[:, None])[:, 0]
            st["bf16_gap"] += (lp16 - (lp - lse)).abs().tolist()
    sd = model.state_dict()
    r = {k: {"mean": float(np.mean(v)), "p99": float(np.percentile(v, 99)), "max": float(np.max(v))}
         for k, v in st.items()}
    r["w_total"] = float(torch.sqrt(sum((p.float() ** 2).sum() for p in sd.values())))
    r["w_emb"] = float(sd["emb.weight"].float().norm())
    r["w_qkv_mean"] = float(np.mean([sd[f"blocks.{l}.qkv.weight"].float().norm().item() for l in range(len(model.blocks))]))
    r["attn_logit_max"] = float(max(amax))
    r["n_tokens"] = len(st["lp_full"])
    res[name] = r
    print(name, json.dumps({k: (round(v["mean"], 4), round(v["p99"], 4)) if isinstance(v, dict) else round(v, 3)
                            for k, v in r.items()}), flush=True)
    del model
    torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
