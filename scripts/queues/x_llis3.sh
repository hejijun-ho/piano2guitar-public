# lab4090 (12-16): GRPO with the round-1 listener terms in the reward. Round 1: listeners rewarded melody-on-top,
# llc_lis3: llc_lis2 kept CA at .81 (default .92). Protect harmony: density hinge at B2 level (3.4 notes/quarter),
# sync weight 2 -> 1 (it also punishes arpeggiated chord tones between source onsets), harm weight 1.0 -> 1.5.
# llc_lis2: llc_lis cut density too far (76 notes/clip vs B2 108; chord accuracy .92 -> .56). Density penalty now a hinge
# above 3.0 notes/quarter (B2 ~3.4), weight 0.5; top / sync unchanged.
# source rhythm and fewer notes (B2 106 notes/clip vs Ours 157); re-ranking 8 candidates alone moved notes only
# 144 -> 130 (candidates too alike), so train the policy itself. Fine-tune of the default tmeldq5_llc, same recipe
# + --lis_w. Card shared with kp (1.7 GB): cap 0.40 (9.8 GB) keeps the total under 50%.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.5,\"play\":0.0}"
COMMON="--eval_every 200 --micro 8 --gen_chunk 96 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_MEM_FRACTION=0.40
P2G_LMEL=_5bp08 python scripts/queues/polite.py --share 10000 --est 120 -- $G --name llc_lis3 --seed 1 --init runs/tmeldq5_llc/best.pt --steps 600 \
  --save_steps 400,600 --resume --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --lis_w '{"top":1.0,"sync":1.0,"npq":0.5,"npq_target":3.4}' \
  --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" >> logs/llc_lis3.log 2>&1 || exit 1
python scripts/queues/polite.py --share 10000 --est 40 -- python scripts/eval_suite.py --system llc_lis3_csr --ckpt runs/llc_lis3/best.pt --parts cond --n_cond 1000 > logs/eval_llc_lis3_csr.log 2>&1
echo "### LLIS3 DONE $(LC_ALL=C date)"
