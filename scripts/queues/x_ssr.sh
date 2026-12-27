# Selective sample replay (VL-Rethinker, Wang et al. 2025) on top of the stable recipe (masked log-probs, anchor,
# lr 1e-5, from Stage 1). Baseline = p4_lr1e5_mlp (same recipe without replay; dev CA .738 / .806 / .854 at 1k/2k/3k).
#   NAME=ssr50 ARGS="--ssr_frac 0.5"                   half a batch of replay, priority |reward - group mean|
#   NAME=ssr50_adv ARGS="--ssr_frac 0.5 --ssr_prio adv" priority |z-scored advantage| (the paper's choice)
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
grpo $NAME --init runs/s1_simp_pz/best.pt --steps ${STEPS:-3000} --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
  --lr 1e-5 --beta 0.01 --kl_clip 5 --ref_reset 200 --masked_lp --style_match 0.5 --style_level --reward "{$RW,$NP}" $ARGS
ev $NAME --ckpt runs/$NAME/best.pt --mode full
echo "### $(date) $NAME DONE"
