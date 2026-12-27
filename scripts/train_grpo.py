"""Stage 2: rule-based GRPO on POP909-CL piano segments with random user conditions (§4, §5, §6)."""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from p2g.evaluate import aggregate, sample_meta  # noqa: E402
from p2g.generate import constraint_for, generate  # noqa: E402
from p2g.rewards.fingering import viterbi  # noqa: E402
from p2g.rewards.total import RewardConfig  # noqa: E402
from p2g.rewards.voicing import doubling_density  # noqa: E402
from p2g import runner as RUN  # noqa: E402
from p2g.runner import load_model, load_split, pool, run  # noqa: E402
from p2g.tokenizer import Tokenizer, tab_pitch_notes  # noqa: E402
from p2g.content import Content, extract  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--prompts", type=int, default=32)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-6)
ap.add_argument("--lr_decay", action="store_true", help="linear lr decay to 0 over --steps (stabilises long beta-0 runs)")
ap.add_argument("--beta", type=float, default=0.04)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--clip_high", type=float, default=0.28)
ap.add_argument("--inner", type=int, default=2)
ap.add_argument("--micro", type=int, default=32)
ap.add_argument("--gen_chunk", type=int, default=0,
                help="generate rollouts in chunks of this many sequences (0 = all prompts*G at once); bounds the KV cache "
                     "so a job fits the 50%% GPU-memory cap (12-15)")
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--tasks", default="T1,T2,T3")
ap.add_argument("--task_probs", default="0.4,0.3,0.3")
ap.add_argument("--risk", type=float, default=0.0, help="T1a risk-sensitive extra weight on the worst samples")
ap.add_argument("--rollout_mode", default="none", help="none | grammar | full")
ap.add_argument("--no_task_rewards", action="store_true", help="A4: gate + base only")
ap.add_argument("--p_lmel", type=float, default=0.0, help="prompt melody = learned-extractor melody (POP909)")
ap.add_argument("--p_lchord", type=float, default=0.0,
                help="prompt chords = learned-recogniser chords (scripts/precompute_lchord.py); the swapped content is "
                     "also the reward reference, so R_harm scores against the learned chords")
ap.add_argument("--p_reduce", type=float, default=0.0,
                help="prompt from the REDUCED piano (P2G_REDUCE=<level>, scripts/precompute_reduce.py) with this p; the "
                     "reward stays against the original piano's content (same lmel / lchord choice)")
ap.add_argument("--eval_lchord", action="store_true", help="dev eval prompts use the learned chords too")
ap.add_argument("--diff_target", action="store_true",
                help="T2: sample a target GAPS-quantile of D per prompt inside the level band (cond['dq'], used by "
                     "reward diff_mode quantile); without it the target is the level centre")
ap.add_argument("--reward", default="{}", help="JSON overrides for RewardConfig (RD ablations)")
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--n_eval", type=int, default=96)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--scale_rewards", type=int, default=1, help="divide advantage by group std")
ap.add_argument("--adv_norm", default="group",
                help="group: divide by each group's std (GRPO) | batch: divide by one std over the whole batch of "
                     "group-centred rewards (Dr. GRPO without the scale change; a near-tied group stays near 0 instead "
                     "of being blown up to unit scale) | floor: divide by max(group std, --std_floor)")
ap.add_argument("--std_floor", type=float, default=0.05, help="--adv_norm floor: lower bound on the group std")
ap.add_argument("--dual_clip", type=float, default=0.0,
                help="dual-clip PPO (Ye et al. 2020): cap the loss of a negative-advantage token at C*|A| so a token whose "
                     "probability has already risen a lot cannot produce an unbounded update (0 = off; 3 is standard)")
ap.add_argument("--adam_b2", type=float, default=0.99,
                help="AdamW beta2. With .99 the second moment of rarely-updated weights (rare tokens) decays within ~100 "
                     "steps, so their next gradient gives a near-full-lr update; .999 remembers ~10x longer")
ap.add_argument("--masked_lp", action="store_true",
                help="compute training log-probs under the grammar-renormalised softmax the sampler actually used, "
                     "instead of the full vocabulary (otherwise updates can move probability onto never-sampled, "
                     "never-penalised illegal tokens)")
ap.add_argument("--ssr_frac", type=float, default=0.0,
                help="selective sample replay (VL-Rethinker, Wang et al. 2025): add this fraction of the batch as "
                     "samples replayed from recent steps, drawn with probability ~ priority^alpha (0 = off)")
ap.add_argument("--ssr_alpha", type=float, default=1.0)
ap.add_argument("--ssr_age", type=int, default=16, help="replay only samples generated in the last N steps")
ap.add_argument("--ssr_buf", type=int, default=4096, help="replay buffer size (samples)")
ap.add_argument("--ssr_prio", default="raw",
                help="raw: |reward - group mean| (how much the sample really differs from its group); "
                     "adv: |advantage| as used in the loss (group z-score, so every group looks equally informative)")
ap.add_argument("--select", default="mac",
                help="dev checkpoint selection. base: mean base reward + .5 CSR (saturates near .88); "
                     "mac: mean over tasks of (MA + CA) / 2 + .5 CSR (keeps seeing chord gains)")
ap.add_argument("--adv_mode", default="total",
                help="total | component (per-component group normalisation) | rank (within-group rank, scale-free) | "
                     "raft (only the best sample of each group, advantage 1: reward-ranked fine-tuning)")
ap.add_argument("--lis_w", default="", help='listener terms from the round-1 listening test added to the reward, '
               'JSON weights top, sync and npq. Optional npq_target penalizes density above a threshold; '
               'npq_target_by_level overrides it per difficulty condition. Optional doubling penalizes '
               'same-onset pitch-class doublings per quarter and chord_coverage rewards source chord-tone coverage.')
ap.add_argument("--style_match", type=float, default=0.0,
                help="weight of the batch distribution-matching texture reward on unconditioned (T1) samples")
ap.add_argument("--style_level", action="store_true",
                help="also apply style matching to T2 samples, against GAPS tabs of the requested difficulty level")
ap.add_argument("--no_ctx", action="store_true", help="ablation: no T1b/T1c continuity/repetition context")
ap.add_argument("--save_steps", default="", help="comma list of steps to also save as stepN.pt")
ap.add_argument("--resume", action="store_true",
                help="continue from runs/<name>/resume.pt if it exists (policy, ref, AdamW, step, best, RNG); else start")
ap.add_argument("--time_budget", type=float, default=float(os.environ.get("P2G_TIME_BUDGET", 0) or 0),
                help="minutes; when this process has run longer, save resume.pt and exit with code 75 (polite.py then "
                     "takes the 10-min GPU break and reruns the same command, which must include --resume)")
ap.add_argument("--ref_reset", type=int, default=0, help="copy the policy into the KL reference every N steps")
ap.add_argument("--kl_clip", type=float, default=0.0, help="clamp the per-token log-ratio to +-c before the k3 KL")
ap.add_argument("--rb_alpha", type=float, default=0.0,
                help="rate-gated exploration bonus (Pixel Reasoner, Wang et al. 2025, eq. 10) on T3 prompts: each "
                     "feasible sample with D >= --rb_dmin gets rb_alpha * max(rb_H - rate, 0), rate = share of such "
                     "samples in its group. Pays only while the fuller-voicing behaviour is rare for that prompt, so it "
                     "switches itself off once learned (0 = off)")
ap.add_argument("--rb_H", type=float, default=0.3, help="target per-prompt rate of D >= rb_dmin samples")
ap.add_argument("--rb_dmin", type=float, default=0.54, help="D threshold (default: d_q33, lower edge of 'int')")
ap.add_argument("--rb_metric", default="D",
                help="indicator of the rate-gated bonus. D: difficulty >= --rb_dmin (gameable: D rises when the same "
                     "voicing moves up the neck). tc: tone coverage (share of the source chord's tones sounding, "
                     "p2g/rewards/total.py tone_coverage) >= --rb_tc")
ap.add_argument("--rb_tc", type=float, default=0.7, help="tone-coverage threshold for --rb_metric tc")
args = ap.parse_args()
listener_weights = json.loads(args.lis_w) if args.lis_w else {}
if not isinstance(listener_weights, dict):
    ap.error("lis_w must be a JSON object")
for term in ("doubling", "chord_coverage"):
    weight = listener_weights.get(term, 0.0)
    if type(weight) not in (int, float) or not np.isfinite(weight) or weight < 0:
        ap.error(f"{term} must be a nonnegative finite weight")
density_by_level = listener_weights.get("npq_target_by_level", {})
if not isinstance(density_by_level, dict) or any(
    level not in ("beg", "int", "adv") or type(target) not in (int, float)
    or not np.isfinite(target) or target < 0
    for level, target in density_by_level.items()
):
    ap.error("npq_target_by_level must map beg, int, or adv to nonnegative finite densities")

random.seed(args.seed)
torch.manual_seed(args.seed)
out = f"runs/{args.name}"
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(f"{out}/args.json", "w"), indent=1)
log = open(f"{out}/log.jsonl", "a")

if os.environ.get("P2G_MEM_FRAC"):  # GPU sharing policy: cap this process's share of the card
    torch.cuda.set_per_process_memory_fraction(float(os.environ["P2G_MEM_FRAC"]))
tok = Tokenizer()
if args.init == "random":  # A5: GRPO only, no Stage 1 (R1-Zero style)
    from p2g.model import Arranger, ModelConfig
    _cfg = ModelConfig(vocab=len(tok))
    policy, ck = Arranger(_cfg).cuda(), {"cfg": _cfg.__dict__}
else:
    policy, ck = load_model(args.init)
ref = copy.deepcopy(policy).eval()
for p in ref.parameters():
    p.requires_grad_(False)
opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, args.adam_b2), weight_decay=0.0)
rcfg = RewardConfig(**json.loads(args.reward))
if args.no_task_rewards:
    rcfg.w_task = {k: 0.0 for k in rcfg.w_task}

train = load_split("pop909", "train")
dev = load_split("pop909", "dev")
for flag, key in (("p_lmel", "lmel"), ("p_lchord", "lchord")):  # never silently train without the requested inputs
    if getattr(args, flag) > 0 and not any(x.get(key) for x in train):
        raise FileNotFoundError(f"--{flag} > 0 but no '{key}' data was loaded (data/processed/{key}_pop909*.pkl)")
by_key = {(x["id"], x["i0"]): x for x in train}
rng = random.Random(args.seed)
eval_set = random.Random(1).sample(dev, args.n_eval)
if args.eval_lchord:  # score dev against the same (learned-chord) content the policy is trained on
    eval_set = [dict(x, content=Content(x["content"].melody, x["content"].beats, list(x["lchord"]), x["content"].bars,
                                        x["content"].bass)) if x.get("lchord") else x for x in eval_set]
if args.p_reduce > 0:  # dev eval: prompt from the reduced piano (E on it), scored against the original E content
    if not any(x.get("red") for x in eval_set):
        raise FileNotFoundError("--p_reduce > 0 but no reduced prompts loaded (set P2G_REDUCE, run precompute_reduce)")
    eval_set = [dict(x, prompt_content=x["red"]["content"]) if x.get("red") else x for x in eval_set]
tasks = args.tasks.split(",")
tprobs = [float(p) for p in args.task_probs.split(",")][:len(tasks)]
cache: dict = {}  # (song, i0) -> best tab generated so far (context for T1b/T1c)
replay: list = []  # selective sample replay buffer (--ssr_frac)
np_rng = np.random.default_rng(args.seed)


def sample_cond(task):
    if task == "T2":
        lv = rng.choice(["beg", "int", "adv"])
        if args.diff_target:
            lo, hi = {"beg": (0.05, 0.30), "int": (0.38, 0.62), "adv": (0.72, 0.97)}[lv]
            return {"diff": lv, "dq": round(rng.uniform(lo, hi), 3)}
        return {"diff": lv}
    if task == "T3":
        c = {}
        if rng.random() < 0.8:
            c["span"] = rng.choice(["60", "70", "80", "90"])
        if rng.random() < 0.5:
            c["barre"] = "no"
        if rng.random() < 0.6:
            c["maxfret"] = rng.choice(["5", "7", "9", "12"])
        return c or {"span": "70"}
    return {}


def make_job(x, task):
    cond = sample_cond(task)
    um = uc = False
    if args.p_lmel > 0 and x.get("lmel") and rng.random() < args.p_lmel:
        um = True
        c0 = x["content"]
        x = dict(x, content=Content(list(x["lmel"]), c0.beats, c0.chords, c0.bars, c0.bass))
    if args.p_lchord > 0 and x.get("lchord") and rng.random() < args.p_lchord:
        uc = True
        c0 = x["content"]
        x = dict(x, content=Content(c0.melody, c0.beats, list(x["lchord"]), c0.bars, c0.bass))
    pcontent = None  # prompt content when it differs from the reward content
    if args.p_reduce > 0 and x.get("red") and rng.random() < args.p_reduce:
        r = x["red"]
        rc = r["content"]
        pcontent = Content(list(r["lmel"]) if um else rc.melody, rc.beats, list(r["lchord"]) if uc else rc.chords,
                           rc.bars, rc.bass)
    prev, ref_tab = None, None
    if task == "T1" and not args.no_ctx:
        pk = (x["id"], x["prev_i0"]) if x.get("prev_i0") is not None else None
        if pk in cache and rng.random() < 0.7:
            prev = cache[pk]
        rk = (x["id"], x["rep_i0"]) if x.get("rep_i0") is not None else None
        if rk in cache and rng.random() < 0.7:
            ref_tab = cache[rk]["tab"]
    ctx_tab = None
    if prev is not None:
        t = prev["tab"]
        lb = t.bars[-1]
        from p2g.score import Bar, Tab, TabNote
        ctx_tab = Tab([TabNote(n.onset - lb.start, n.dur, n.string, n.fret, n.pitch) for n in t.notes
                       if n.onset >= lb.start - 1e-6], [Bar(0.0, lb.length, lb.num, lb.den)], t.tuning, t.capo, t.tempo)
    content = pcontent if pcontent is not None else x["content"]
    draft = x.get("draft") if RUN.USE_DRAFT else None
    pc = RUN.prompt_cond(cond)  # reward still uses the user condition `cond`
    prompt = tok.encode_prompt(content, pc, ctx_tab, ref_tab, draft)
    budget = policy.cfg.max_len - 450  # leave room for the generated tab
    if len(prompt) > budget and ref_tab is not None:
        ref_tab = None
        prompt = tok.encode_prompt(content, pc, ctx_tab, None, draft)
    if len(prompt) > budget and ctx_tab is not None:
        prev, ctx_tab = None, None
        prompt = tok.encode_prompt(content, pc, None, None, draft)
    return {"x": x, "task": task, "cond": cond, "prompt": prompt, "prev": prev, "ref_tab": ref_tab}


def _score_job(a):
    from p2g.rewards.total import total_reward
    job, ids, cfg = a
    x = job["x"]
    content, bars, tuning, tempo = sample_meta(x)
    R = total_reward(_tok(), ids, content, job["cond"], tuning, tempo, cfg, prev=job["prev_info"],
                     ref_tab=job["ref_tab"])
    if R.get("gate") == 1.0:
        fr = viterbi(R["tab"])
        out_c = extract(tab_pitch_notes(R["tab"]), bars)
        R["last_pos"] = fr.positions[-1] if fr.positions else None
        R["out_last_pitch"] = out_c.melody[-1].pitch if out_c.melody else None
    return R


_T = None


def _tok():
    global _T
    if _T is None:
        _T = Tokenizer()
    return _T


DIAG_KEYS = ("gate", "mel", "harm", "play", "diff", "style_match", "cont", "hand")


def reward_diagnostics(Rs, rewards):
    """Is each reward term a usable learning signal? Per component, over the groups where it is defined:
    dead = share of groups whose G samples all score the same (zero advantage from this term: sparse signal),
    sat  = share of samples at the maximum (>= .999: nothing left to learn),
    std  = mean within-group std, share = mean within-group correlation with the total reward (how much of the
    advantage this term drives). dead_total = groups that produce no gradient at all."""
    G = args.G
    out = {"dead_total": float(np.mean(rewards.std(1) < 1e-6))}
    zt = (rewards - rewards.mean(1, keepdims=True)) / (rewards.std(1, keepdims=True) + 1e-8)
    for k in DIAG_KEYS:
        v = np.full(len(Rs), np.nan, np.float32)
        for i, R in enumerate(Rs):
            if k == "gate":
                v[i] = R.get("gate", 0.0)
            elif R.get("gate") == 1.0 and k in R:
                v[i] = R[k]
        v = v.reshape(-1, G)
        ok = ~np.isnan(v).any(1)
        if not ok.any():
            continue
        vv = v[ok]
        sd = vv.std(1)
        z = (vv - vv.mean(1, keepdims=True)) / (sd[:, None] + 1e-8)
        live = sd > 1e-6
        out[f"dead_{k}"] = float(np.mean(~live))
        out[f"sat_{k}"] = float(np.mean(vv >= 0.999))
        out[f"std_{k}"] = float(sd.mean())
        out[f"share_{k}"] = float(np.mean((z * zt[ok]).mean(1)[live])) if live.any() else 0.0
    return {k: round(x, 4) for k, x in out.items()}


def seq_logprobs(model, seqs, plens, gmasks=None):
    """Per-token log-probs of generated parts. seqs: list of full id lists; plens: prompt lengths.
    gmasks: optional per-sequence (n_generated, vocab) bool arrays of legal tokens -> renormalise over them."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    ids = ids.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids[:, :-1])
    logits = logits.float()
    if gmasks is not None:
        allowed = torch.ones(logits.shape, dtype=torch.bool)
        for i, (s, p) in enumerate(zip(seqs, plens)):
            m = torch.from_numpy(gmasks[i][:len(s) - p])
            allowed[i, p - 1:p - 1 + len(m), :m.shape[1]] = m
        logits = logits.masked_fill(~allowed.cuda(), float("-inf"))
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
    mask = torch.zeros_like(lp)
    for i, (s, p) in enumerate(zip(seqs, plens)):
        mask[i, p - 1:len(s) - 1] = 1.0
    return lp, mask


def evaluate_dev():
    res = {}
    for name, cond in [("T1", {}), ("T2_beg", {"diff": "beg"}), ("T2_adv", {"diff": "adv"}),
                       ("T3", {"span": "70", "barre": "no", "maxfret": "7"})]:
        rows, groups, _ = run(policy, tok, eval_set, [cond] * len(eval_set),
                              mode="grammar" if args.rollout_mode != "none" else "none", G=4)
        a = aggregate(rows, groups)
        res[name] = {k: round(a[k], 4) for k in ("gate", "PR", "MA", "CA", "CC", "base", "pass1", "worst_base",
                                                  "worst_MA", "diversity", "D", "csr_diff", "csr_hand", "r_tex",
                                                  "r_idiom") if k in a}
    return res


t0 = time.time()
best = -1e9
start = 1
RESUME = f"{out}/resume.pt"


def save_resume(step):
    torch.save({"model": policy.state_dict(), "ref": ref.state_dict(), "opt": opt.state_dict(), "step": step,
                "best": best, "rng": rng.getstate(), "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, RESUME + ".tmp")
    os.replace(RESUME + ".tmp", RESUME)


if args.resume and os.path.exists(RESUME):
    R0 = torch.load(RESUME, map_location="cuda", weights_only=False)
    policy.load_state_dict(R0["model"])
    ref.load_state_dict(R0["ref"])
    opt.load_state_dict(R0["opt"])
    start, best = R0["step"] + 1, R0["best"]
    rng.setstate(R0["rng"])
    random.setstate(R0["py_rng"])
    np.random.set_state(R0["np_rng"])
    torch.set_rng_state(R0["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in R0["cuda_rng"]])
    print(json.dumps({"resumed_from_step": R0["step"], "best": best}), flush=True)
    del R0
for step in range(start, args.steps + 1):
    # ---------- rollouts ----------
    policy.eval()
    batch = rng.sample(train, args.prompts)
    jobs = [make_job(x, rng.choices(tasks, tprobs)[0]) for x in batch]
    prompts = [j["prompt"] for j in jobs for _ in range(args.G)]
    cons = None
    if args.rollout_mode != "none":
        cons = [constraint_for(tok, j["x"]["bars"], j["cond"], args.rollout_mode) for j in jobs for _ in range(args.G)]
    with torch.no_grad():
        want_masks = args.masked_lp and cons is not None
        ch = args.gen_chunk if args.gen_chunk > 0 else len(prompts)
        gens, gmasks = [], ([] if want_masks else None)
        for c0 in range(0, len(prompts), ch):
            g_out = generate(policy, tok, prompts[c0:c0 + ch], None if cons is None else cons[c0:c0 + ch],
                             temperature=args.temperature, max_new=700, return_masks=want_masks)
            if isinstance(g_out, tuple):
                gens += g_out[0]
                gmasks += g_out[1]
            else:
                gens += g_out
    for j in jobs:
        p = j["prev"]
        j["prev_info"] = None if p is None else {
            "pos": p["last_pos"], "out_last_pitch": p["out_last_pitch"],
            "src_last_pitch": by_key[(j["x"]["id"], j["x"]["prev_i0"])]["content"].melody[-1].pitch
            if by_key[(j["x"]["id"], j["x"]["prev_i0"])]["content"].melody else None}
    flat_jobs = [j for j in jobs for _ in range(args.G)]
    Rs = pool().map(_score_job, [({k: v for k, v in j.items() if k != "prev"}, g, rcfg)
                                 for j, g in zip(flat_jobs, gens)], chunksize=4)
    if listener_weights:
        from p2g.arrange import listener_terms
        lw = listener_weights
        for j, R in zip(flat_jobs, Rs):
            if R.get("gate") == 1.0 and R.get("tab") is not None and R["tab"].notes:
                lt = listener_terms(j["x"], R["tab"])
                # npq_target: penalise only density above the target (llc_lis, a plain linear penalty, cut notes to
                # 2/3 of B2's and chord accuracy .92 -> .56; 12-16)
                density_target = density_by_level.get(j["cond"].get("diff"), lw.get("npq_target"))
                dens = lt["npq"] if density_target is None else max(0.0, lt["npq"] - density_target)
                R["lis"] = lw.get("top", 0.0) * lt["top"] + lw.get("sync", 0.0) * lt["sync"] - lw.get("npq", 0.0) * dens
                if lw.get("doubling"):
                    R["lis_doubling"] = doubling_density(R["tab"])
                    R["lis"] -= lw["doubling"] * R["lis_doubling"]
                R["lis"] += lw.get("chord_coverage", 0.0) * R["tc"]
                R["lis_npq"], R["lis_sync"] = lt["npq"], lt["sync"]
                R["total"] += R["lis"]
    if args.style_match > 0:
        from p2g.rewards.style import idiom_features, match_rewards
        groups: dict = {}
        for i, (j, R) in enumerate(zip(flat_jobs, Rs)):
            if R.get("gate") != 1.0 or not R["tab"].notes:
                continue
            c = j["cond"]
            if not c:
                groups.setdefault(None, []).append(i)
            elif args.style_level and set(c) - {"dq"} == {"diff"}:  # dq = sampled difficulty target (--diff_target)
                groups.setdefault(c["diff"], []).append(i)
        for lv, idx in groups.items():
            rm = match_rewards([idiom_features(Rs[i]["tab"]) for i in idx], level=lv)
            for i, r in zip(idx, rm):
                Rs[i]["style_match"] = float(r)
                Rs[i]["total"] += args.style_match * float(r)
    rb_rates = []
    if args.rb_alpha > 0:
        for pi, j in enumerate(jobs):
            if not any(j["cond"].get(k, "any") != "any" for k in ("span", "barre", "maxfret")):
                continue
            idx = range(pi * args.G, (pi + 1) * args.G)
            hit = [Rs[i].get("gate") == 1.0 and Rs[i].get("hand_ok", 0.0) == 1.0 and
                   (Rs[i].get("tc", 0.0) >= args.rb_tc if args.rb_metric == "tc" else Rs[i].get("D", 0.0) >= args.rb_dmin)
                   for i in idx]
            rate = float(np.mean(hit))
            bonus = args.rb_alpha * max(args.rb_H - rate, 0.0)
            for i, h in zip(idx, hit):
                Rs[i]["rb"] = bonus * h
                Rs[i]["total"] += bonus * h
            rb_rates.append(rate)
    rewards = np.array([R["total"] for R in Rs], np.float32).reshape(args.prompts, args.G)
    diag = reward_diagnostics(Rs, rewards)

    # cache best sample per segment for future T1b/T1c context
    for pi, j in enumerate(jobs):
        k = int(rewards[pi].argmax())
        R = Rs[pi * args.G + k]
        if R.get("gate") == 1.0 and not j["cond"]:
            cache[(j["x"]["id"], j["x"]["i0"])] = {"tab": R["tab"], "last_pos": R.get("last_pos"),
                                                   "out_last_pitch": R.get("out_last_pitch")}

    # ---------- advantages ----------
    mean = rewards.mean(1, keepdims=True)
    std = rewards.std(1, keepdims=True)
    adv = rewards - mean
    if args.scale_rewards:
        if args.adv_norm == "batch":
            adv = adv / (adv.std() + 1e-4)
        elif args.adv_norm == "floor":
            adv = adv / np.maximum(std, args.std_floor)
        else:
            adv = adv / (std + 1e-4)
    if args.adv_mode == "component":
        # normalise each reward component inside the group before weighting, so a component with large spread
        # (e.g. R_diff jumping 0<->1) cannot drown the small but consistent ones (melody/harmony details)
        wb = {k: v for k, v in rcfg.w_base.items() if rcfg.use_tex or k != "tex"}
        sb = sum(wb.values())
        comp_w = {**{k: v / sb for k, v in wb.items()}, **rcfg.w_task, "gate": 1.0}
        adv = np.zeros_like(rewards)
        for k, w in comp_w.items():
            if w == 0 or (k != "gate" and not any(k in R for R in Rs)):
                continue
            # gate-failing samples score 0 on every component (and 0 on the gate component)
            v = np.array([R.get("gate", 0.0) if k == "gate" else (R.get(k, 0.0) if R.get("gate") == 1.0 else 0.0)
                          for R in Rs], np.float32).reshape(args.prompts, args.G)
            z = (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-4)  # constant -> 0
            adv += w * z
        adv = adv / (adv.std(1, keepdims=True) + 1e-4)
    if args.adv_mode == "rank":
        # scale-free: only the order inside the group matters, so a term with a large spread (style matching,
        # R_diff jumps) cannot dominate by magnitude; ties share their mean rank
        from scipy.stats import rankdata
        rk = np.stack([rankdata(r) for r in rewards]).astype(np.float32)
        adv = (rk - rk.mean(1, keepdims=True)) / (rk.std(1, keepdims=True) + 1e-4)
    elif args.adv_mode == "raft":
        adv = np.zeros_like(rewards)
        live = rewards.std(1) > 1e-6
        adv[np.arange(len(rewards))[live], rewards[live].argmax(1)] = 1.0
    if args.risk > 0:
        worst = rewards <= np.quantile(rewards, 0.25, axis=1, keepdims=True)
        adv = np.where(worst & (adv < 0), adv * (1 + args.risk), adv)
    advf = adv.reshape(-1)
    dev_raw = np.abs(rewards - rewards.mean(1, keepdims=True)).reshape(-1)
    keep = [i for i in range(len(gens)) if abs(advf[i]) > 1e-6]

    # ---------- policy update (eval mode = no dropout, so ratio == 1 before the first step) ----------
    policy.eval()
    items = [{"seq": prompts[i] + gens[i], "plen": len(prompts[i]), "gm": None if gmasks is None else gmasks[i],
              "adv": float(advf[i]), "prio": float(dev_raw[i] if args.ssr_prio == "raw" else abs(advf[i])),
              "step": step, "old": None} for i in keep]
    n_cur = len(items)
    if args.ssr_frac > 0 and replay:
        live = [it for it in replay if step - it["step"] <= args.ssr_age]
        replay[:] = live
        if live:
            pr = np.array([max(it["prio"], 1e-8) ** args.ssr_alpha for it in live])
            k = min(len(live), int(round(args.ssr_frac * n_cur)))
            pick = np_rng.choice(len(live), size=k, replace=False, p=pr / pr.sum())
            items += [live[i] for i in pick]
    with torch.no_grad():
        ref_lp = []
        for s in range(0, len(items), args.micro):
            bt = items[s:s + args.micro]
            seqs_b, plens_b = [it["seq"] for it in bt], [it["plen"] for it in bt]
            gm = None if gmasks is None else [it["gm"] for it in bt]
            rl, _ = seq_logprobs(ref, seqs_b, plens_b, gm)
            ref_lp.append(rl)
            if any(it["old"] is None for it in bt):  # fresh samples: behaviour log-probs = current policy
                lp, _ = seq_logprobs(policy, seqs_b, plens_b, gm)
                for r, it in enumerate(bt):
                    if it["old"] is None:
                        it["old"] = lp[r, :len(it["seq"]) - 1].cpu()
    if args.ssr_frac > 0:  # fresh samples join the buffer (replayed ones keep their original step / old log-probs)
        replay += [it for it in items[:n_cur] if it["prio"] > 1e-6]
        del replay[:max(0, len(replay) - args.ssr_buf)]
    n_tok = sum(len(it["seq"]) - it["plen"] for it in items)
    stats = {"kl": 0.0, "clipfrac": 0.0, "pg": 0.0, "gnorm": 0.0, "lr_max": 0.0, "lr_big": 0.0,
             "n_replay": len(items) - n_cur}
    for _ in range(args.inner):
        opt.zero_grad(set_to_none=True)
        for b, s in enumerate(range(0, len(items), args.micro)):
            bt = items[s:s + args.micro]
            lp, mask = seq_logprobs(policy, [it["seq"] for it in bt], [it["plen"] for it in bt],
                                    None if gmasks is None else [it["gm"] for it in bt])
            old_b = torch.zeros_like(lp)
            for r, it in enumerate(bt):
                old_b[r, :len(it["old"])] = it["old"].to(lp.device)
            ratio = torch.exp(lp - old_b)
            A = torch.tensor([it["adv"] for it in bt], device=lp.device)[:, None]
            pg = -torch.minimum(ratio * A, torch.clamp(ratio, 1 - args.clip, 1 + args.clip_high) * A)
            if args.dual_clip > 0:
                pg = torch.where(A < 0, torch.minimum(pg, -args.dual_clip * A), pg)
            with torch.no_grad():  # how far single tokens have moved since the rollout (precursor of collapse)
                lr_abs = ((lp - old_b).abs() * mask)
                stats["lr_max"] = max(stats["lr_max"], lr_abs.max().item())
                stats["lr_big"] += (lr_abs > 1.0).float().sum().item() / max(n_tok, 1) / args.inner
            d = ref_lp[b][:, :lp.shape[1]] - lp
            if args.kl_clip > 0:
                d = d.clamp(-args.kl_clip, args.kl_clip)
            kl = torch.exp(d) - d - 1
            loss = ((pg + args.beta * kl) * mask).sum() / max(n_tok, 1)
            loss.backward()
            stats["kl"] += (kl * mask).sum().item() / max(n_tok, 1) / args.inner
            stats["pg"] += (pg * mask).sum().item() / max(n_tok, 1) / args.inner
            stats["clipfrac"] += (((ratio - 1).abs() > args.clip).float() * mask).sum().item() / max(n_tok, 1) / args.inner
        stats["gnorm"] += float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)) / args.inner
        if args.lr_decay:
            for g in opt.param_groups:
                g["lr"] = args.lr * (1 - (step - 1) / args.steps)
        opt.step()

    # ---------- logging ----------
    gate = np.mean([R.get("gate", 0.0) for R in Rs])
    comp = {k: float(np.mean([R[k] for R in Rs if k in R])) for k in
            ("base", "mel", "harm", "play", "tex", "idiom", "diff", "hand", "cont", "rep", "rel", "mel_strict",
             "chordrec", "diff_ok", "style", "style_match", "rb", "tc", "D", "lis", "lis_npq", "lis_sync",
             "lis_doubling") if any(k in R for R in Rs)}
    rec = {"step": step, "reward": float(rewards.mean()), "reward_std": float(std.mean()), "gate": float(gate),
           **{f"r_{k}": round(v, 4) for k, v in comp.items()}, **{k: round(v, 5) for k, v in stats.items()},
           "rb_rate": float(np.mean(rb_rates)) if rb_rates else None, "len": float(np.mean([len(g) for g in gens])), "cache": len(cache), "kept": len(keep), **diag,
           "t": round(time.time() - t0, 1)}
    log.write(json.dumps(rec) + "\n")
    log.flush()
    if step % 10 == 0:
        print(json.dumps(rec), flush=True)
    if args.ref_reset and step % args.ref_reset == 0:
        ref.load_state_dict(policy.state_dict())
    if str(step) in args.save_steps.split(","):
        torch.save({"model": policy.state_dict(), "cfg": ck["cfg"], "step": step, "args": vars(args),
                    "draft": RUN.USE_DRAFT, "tex": RUN.USE_TEX},
                   f"{out}/step{step}.pt")
    if step % args.eval_every == 0 or step == args.steps:
        ev = evaluate_dev()
        csr = 0.5 * np.mean([v.get("csr_diff", v.get("csr_hand", 0)) for k, v in ev.items() if k != "T1"])
        scores = {"score_base": float(np.mean([v.get("base", 0) for v in ev.values()]) + csr),
                  "score_mac": float(np.mean([(v.get("MA", 0) + v.get("CA", 0)) / 2 for v in ev.values()]) + csr)}
        score = scores["score_" + args.select]
        print(json.dumps({"step": step, "eval": ev, "score": score, **scores}), flush=True)
        log.write(json.dumps({"step": step, "eval": ev, "score": float(score), **scores}) + "\n")
        log.flush()
        ckd = {"model": policy.state_dict(), "cfg": ck["cfg"], "step": step, "args": vars(args), "eval": ev,
               "draft": RUN.USE_DRAFT, "tex": RUN.USE_TEX}
        torch.save(ckd, f"{out}/last.pt")
        if score > best:
            best = score
            torch.save(ckd, f"{out}/best.pt")
        if args.resume and step < args.steps:
            save_resume(step)  # a reboot loses at most eval_every steps
    if args.resume and args.time_budget and step < args.steps and time.time() - t0 > args.time_budget * 60:
        save_resume(step)
        print(json.dumps({"pause_at_step": step, "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        sys.exit(75)
