"""Stage 1: self-supervised reconstruction on GAPS (content [+ hindsight cond, ctx] -> original tab).
Model selection on behavior (POP909 dev generations scored by the rule-based metrics), not only val loss."""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from p2g.data import Stage1Dataset, collate, collate_nce  # noqa: E402
from p2g.model import Arranger, ModelConfig  # noqa: E402
from p2g.runner import load_split, run, set_draft, set_tex, summarize  # noqa: E402
from p2g.tokenizer import Tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--d_model", type=int, default=768)
ap.add_argument("--n_layer", type=int, default=12)
ap.add_argument("--n_head", type=int, default=12)
ap.add_argument("--d_ff", type=int, default=2048)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--label_smoothing", type=float, default=0.0)
ap.add_argument("--capo", type=int, default=7)
ap.add_argument("--p_capo", type=float, default=0.5)
ap.add_argument("--pianoize", type=float, default=0.5)
ap.add_argument("--p_oct", type=float, default=0.5)
ap.add_argument("--p_enrich", type=float, default=0.3)
ap.add_argument("--p_dense", type=float, default=0.3)
ap.add_argument("--p_noise", type=float, default=0.08)
ap.add_argument("--p_drop", type=float, default=0.25)
ap.add_argument("--p_loose", type=float, default=0.3)
ap.add_argument("--p_ctx", type=float, default=0.5)
ap.add_argument("--p_rep", type=float, default=0.7)
ap.add_argument("--eval_every", type=int, default=2000)
ap.add_argument("--n_eval", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", default=None)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--gaps_name", default="gaps", help="gaps | gaps_stride1 (denser training windows)")
ap.add_argument("--capo_cond", type=int, default=0, help="expose the (virtual) capo as an input condition")
ap.add_argument("--p_simplify", type=float, default=0.0, help="simplification augmentation for condition learning")
ap.add_argument("--p_draft", type=float, default=0.0, help="draft refinement: rule-based draft (B2) in the prompt")
ap.add_argument("--p_pseudo", type=float, default=0.0, help="content = E(pseudo-piano rendering of the tab)")
ap.add_argument("--p_tmel", type=float, default=0.0, help="content melody thinned towards a real melody (p2g.data.thin_melody)")
ap.add_argument("--tex_cond", type=int, default=0, help="texture condition tex_full/tex_thin (simplified targets)")
ap.add_argument("--nce", type=float, default=0.0,
                help="weight of an InfoNCE auxiliary loss: the hidden state at <tab> of a window's prompt vs. the same "
                     "window with independently pianoized content (positives); other pieces in the batch = negatives")
ap.add_argument("--nce_bare", action="store_true",
                help="InfoNCE view B = content only (no conditions/context tokens)")
ap.add_argument("--nce_messy", action="store_true", help="InfoNCE view B also gets messy() timing errors")
ap.add_argument("--p_messy", type=float, default=0.0, help="CE input: p of messy() timing errors")
ap.add_argument("--nce_tau", type=float, default=0.1, help="InfoNCE temperature")
ap.add_argument("--nce_dim", type=int, default=128, help="InfoNCE projection size")
args = ap.parse_args()

torch.manual_seed(args.seed)
random.seed(args.seed)
out_dir = f"runs/{args.name}"
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(args), open(f"{out_dir}/args.json", "w"), indent=1)
log = open(f"{out_dir}/log.jsonl", "a")

tok = Tokenizer()
train = load_split(args.gaps_name, "train")
val = load_split("gaps", "val")
pop_dev = load_split("pop909", "dev")
rng = random.Random(0)
pop_eval = rng.sample(pop_dev, args.n_eval)
gaps_eval = rng.sample(val, min(args.n_eval, len(val)))

aug = dict(capo=args.capo, p_capo=args.p_capo, pianoize=args.pianoize, p_drop=args.p_drop, p_loose=args.p_loose,
           p_ctx=args.p_ctx, p_rep=args.p_rep, p_oct=args.p_oct, p_enrich=args.p_enrich, p_dense=args.p_dense,
           p_noise=args.p_noise, capo_cond=args.capo_cond, p_simplify=args.p_simplify, p_draft=args.p_draft,
           p_pseudo=args.p_pseudo, tex_cond=args.tex_cond, p_tmel=args.p_tmel, nce=args.nce > 0, nce_bare=args.nce_bare, nce_messy=args.nce_messy, p_messy=args.p_messy)
set_draft(args.p_draft > 0)
set_tex(args.tex_cond > 0)
if args.p_draft > 0:
    n_d = sum("draft" in x for x in train)
    print(f"drafts: {n_d}/{len(train)} train, {sum('draft' in x for x in pop_eval)}/{len(pop_eval)} pop eval")
ds = Stage1Dataset(train, tok, True, aug, seed=args.seed)
vds = Stage1Dataset(val, tok, False, {"tex_cond": args.tex_cond, "p_draft": args.p_draft})
dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=8, drop_last=True,
                                 collate_fn=lambda b: (collate_nce if args.nce > 0 else collate)(b, tok.pad),
                                 persistent_workers=True)
vdl = torch.utils.data.DataLoader(vds, batch_size=args.bs, shuffle=False, num_workers=4,
                                  collate_fn=lambda b: collate(b, tok.pad))

cfg = ModelConfig(vocab=len(tok), d_model=args.d_model, n_layer=args.n_layer, n_head=args.n_head, d_ff=args.d_ff,
                  dropout=args.dropout)
model = Arranger(cfg).cuda()
if args.init:
    sd = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
    cur = model.state_dict()
    for k in ("emb.weight", "head.weight"):  # vocab grew (new appended tokens): keep old rows, init new ones
        if k in sd and sd[k].shape[0] < cur[k].shape[0]:
            w = cur[k].clone().cpu()
            w[: sd[k].shape[0]] = sd[k]
            sd[k] = w
    model.load_state_dict(sd)
print(f"params {model.n_params() / 1e6:.1f}M, train windows {len(train)}", flush=True)
proj = torch.nn.Sequential(torch.nn.Linear(args.d_model, args.d_model), torch.nn.GELU(),
                           torch.nn.Linear(args.d_model, args.nce_dim)).cuda() if args.nce > 0 else None
params = list(model.named_parameters()) + (list(proj.named_parameters()) if proj is not None else [])
decay = [p for n, p in params if p.dim() >= 2]
no_decay = [p for n, p in params if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=True)


def lr_at(s):
    if s < args.warmup:
        return args.lr * s / args.warmup
    p = (s - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def val_loss():
    model.eval()
    tot = n = 0
    for ids, lab in vdl:
        ids, lab = ids.cuda(), lab.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(ids)
        l = F.cross_entropy(lg.float().view(-1, lg.size(-1)), lab.view(-1), ignore_index=-100, reduction="sum")
        tot += l.item()
        n += (lab != -100).sum().item()
    model.train()
    return tot / n


def behavior():
    rows, _, _ = run(model, tok, pop_eval, [{}] * len(pop_eval), mode="grammar", greedy=False, temperature=1.0)
    pop = summarize(rows)
    rows_g, _, _ = run(model, tok, gaps_eval, [{}] * len(gaps_eval), mode="grammar", greedy=False)
    gp = summarize(rows_g)
    sub = pop_eval[:64]
    csr = {}
    for name, c in (("beg", {"diff": "beg"}), ("adv", {"diff": "adv"}),
                    ("hand", {"span": "70", "barre": "no", "maxfret": "7"})):
        r, _, _ = run(model, tok, sub, [c] * len(sub), mode="grammar")
        s = summarize(r)
        csr[name] = s.get("csr_diff", s.get("csr_hand", 0.0))
        csr[name + "_D"] = s.get("D", 0.0)
    pop["csr"] = csr
    model.train()
    return pop, gp


step, best, micro = 0, -1e9, 0
t0 = time.time()
model.train()
while step < args.steps:
    for batch in dl:
        ids, lab = batch[0].cuda(non_blocking=True), batch[1].cuda(non_blocking=True)
        nce_stats = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.nce > 0:
                lg, h = model(ids, return_hidden=True)
                pb, ia, ib, piece = (t.cuda(non_blocking=True) for t in batch[2:])
                _, hb = model(pb, return_hidden=True)
                r = torch.arange(ids.shape[0], device=ids.device)
                za, zb = proj(h[r, ia]), proj(hb[r, ib])
        loss_ce = F.cross_entropy(lg.float().view(-1, lg.size(-1)), lab.view(-1), ignore_index=-100,
                                  label_smoothing=args.label_smoothing) if args.nce > 0 else None
        if args.nce > 0:
            z = F.normalize(torch.cat([za, zb]).float(), dim=-1)  # (2N, k)
            n = za.shape[0]
            sim = z @ z.T / args.nce_tau
            pid = torch.cat([piece, piece])
            pos = torch.cat([r + n, r])
            same = pid[:, None] == pid[None, :]  # self, positive and same-piece windows: not negatives
            mask = same.clone()
            mask[torch.arange(2 * n, device=z.device), pos] = False  # keep the positive in the denominator
            sim = sim.masked_fill(mask, float("-inf"))
            loss_nce = F.cross_entropy(sim, pos)
            loss = loss_ce + args.nce * loss_nce
            with torch.no_grad():
                cs = z @ z.T
                negm = ~same
                nce_stats = {"nce": loss_nce.item(), "cos_pos": cs[torch.arange(2 * n, device=z.device), pos].mean().item(),
                             "cos_neg": (cs[negm].mean().item() if negm.any() else 0.0), "ce": loss_ce.item()}
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(ids)
            loss = F.cross_entropy(lg.float().view(-1, lg.size(-1)), lab.view(-1), ignore_index=-100,
                                   label_smoothing=args.label_smoothing)
        (loss / args.accum).backward()
        micro += 1
        if micro % args.accum:
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0:
            rec = {"step": step, "loss": loss.item(), "gn": gn.item(), "lr": lr_at(step), "t": time.time() - t0,
                   **nce_stats}
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            vl = val_loss()
            pop, gp = behavior()
            keys = ["gate", "PR", "MA", "CA", "CC", "base", "pass1", "r_mel", "r_harm", "r_play", "r_tex", "r_idiom"]
            rec = {"step": step, "val_loss": vl, "pop": {k: round(pop.get(k, 0), 4) for k in keys},
                   "gaps": {k: round(gp.get(k, 0), 4) for k in keys}, "pop_err": pop.get("errors"),
                   "csr": {k: round(v, 3) for k, v in pop["csr"].items()}}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            c = pop["csr"]
            sel = pop.get("base", 0) * pop.get("gate", 0) + 0.5 * (c["beg"] + c["adv"] + c["hand"]) / 3
            ck = {"model": model.state_dict(), "cfg": cfg.__dict__, "step": step, "args": vars(args), "val_loss": vl,
                  "pop": pop, "draft": args.p_draft > 0, "tex": args.tex_cond > 0,
                  "nce_proj": proj.state_dict() if proj is not None else None}
            torch.save(ck, f"{out_dir}/last.pt")
            if sel > best:
                best = sel
                torch.save(ck, f"{out_dir}/best.pt")
        if step >= args.steps:
            break
print("done", best)
