# Round 8 (lab4090): x5dq showed the default recipe has plateaued (2000 more steps: dev T1 CA peaks at step 1000, CSR .920
# vs .925). Next lever = robustness to learned melodies WITHOUT the melody-thinning Stage 1: start from the default
# x4dq_mlp and add --p_lmel 0.5 (half the prompts use learned melodies) on top of the quantile difficulty target.
# Compare with tmeldq_mlp (lab5090-1: same GRPO recipe, but from the tmel Stage-1 line).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
$G --name x4tmel_mlp --init runs/x4dq_mlp/last.pt --steps 2000 --save_steps 1000,2000 --lr 5e-6 $COMMON --p_lmel 0.5 --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/x4tmel_mlp.log 2>&1
python scripts/eval_suite.py --system x4tmel_mlp --ckpt runs/x4tmel_mlp/best.pt --mode full > logs/eval_x4tmel.log 2>&1
python scripts/eval_suite.py --system x4tmel_mlp_csr --ckpt runs/x4tmel_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_x4tmel_csr.log 2>&1
python scripts/oracle_content.py --ckpt runs/x4tmel_mlp/best.pt --melody_ckpt runs/melody_ext3/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_x4tmel_mlp.json > logs/oc_x4tmel.log 2>&1
echo "### X4TMEL DONE $(LC_ALL=C date)"
