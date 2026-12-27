# Round 8 (lab4090): is the new default still improving? x4dq_mlp + 2000 more steps (same recipe, fresh AdamW).
# x4dq dev curve was still rising at step 1500; compare large CSR + full eval with x4dq_mlp.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
$G --name x5dq_mlp --init runs/x4dq_mlp/last.pt --steps 2000 --save_steps 1000,2000 --lr 5e-6 $COMMON --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/x5dq_mlp.log 2>&1
python scripts/eval_suite.py --system x5dq_mlp --ckpt runs/x5dq_mlp/best.pt --mode full > logs/eval_x5dq_mlp.log 2>&1
python scripts/eval_suite.py --system x5dq_mlp_csr --ckpt runs/x5dq_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_x5dq_csr.log 2>&1
echo "### $(date) X5DQ DONE"
