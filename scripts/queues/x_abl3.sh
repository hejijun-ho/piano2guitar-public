# Reward / heuristic ablations of the final recipe, SHORT runs first (300 GRPO steps from Stage 1 s1_simp_pz),
# one term removed or one heuristic swapped per run. Logs carry per-term signal diagnostics (dead/sat/share),
# evals carry shortcut probes (mel_P/mel_R, shape_rep, mono_frac, beat_cov). lab4090 (one RTX 4090, --micro 16).
source scripts/queues/common.sh
python scripts/reward_probe.py --n 300 --ckpt runs/fin_ctx/best.pt --out results/reward_probe.json > logs/reward_probe.log 2>&1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
WB='"w_base":{"mel":1.0,"harm":1.0,"play":1.0}'
COMMON="--init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --lr 5e-6 --beta 0 --no_ctx --style_level"
run() { name=$1; shift; grpo $name $COMMON "$@"; ev $name --ckpt runs/$name/best.pt --mode full --parts base,cond; }
ev ab_s1 --ckpt runs/s1_simp_pz/best.pt --mode full --parts base,cond   # no RL (reference)
run ab_full      --style_match 0.5 --reward "{$RW,$WB}"
run ab_no_mel    --style_match 0.5 --reward "{$RW,\"w_base\":{\"mel\":0.0,\"harm\":1.0,\"play\":1.0}}"
run ab_no_harm   --style_match 0.5 --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":0.0,\"play\":1.0}}"
run ab_no_play   --style_match 0.5 --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}}"
run ab_no_diff   --style_match 0.5 --reward "{$RW,$WB,\"w_task\":{\"rel\":1.0,\"cont\":0.3,\"rep\":0.3,\"diff\":0.0,\"hand\":0.8}}"
run ab_no_style  --style_match 0.0 --reward "{$RW,$WB}"
run ab_h_mel     --style_match 0.5 --reward "{\"mel_strict\":0.0,\"harm_chordrec\":1.0,$WB}"
run ab_h_harm    --style_match 0.5 --reward "{\"mel_strict\":1.0,\"harm_chordrec\":0.0,$WB}"
run ab_h_play    --style_match 0.5 --reward "{$RW,$WB,\"play_mode\":\"local\"}"
# stabiliser, short check only (does a moving KL anchor cost anything?): fin_ctx + 300 steps, beta .01, clipped
# log-ratio, reference reset every 100 steps; extend only if this is neutral or better
grpo st_short --init runs/fin_ctx/best.pt --steps 300 --eval_every 100 --micro 16 --lr 5e-6 --beta 0.01 --kl_clip 5 --ref_reset 100 --style_match 0.5 --style_level --reward "{$RW,$WB}"
ev st_short --ckpt runs/st_short/best.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
