# Round 8 (lab4090): default candidate = x4_mlp (best CA, CSR on par with mlp8k8 on the large test) + the
# quantile difficulty target that won the A/B (dq3q: CSR mean .918 vs control .896 / hybrid .900; int +.058).
# 1500 steps, then full test eval, large CSR (n_cond 1000) and oracle content with learned chords.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
$G --name x4dq_mlp --init runs/x4_mlp/best.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/x4dq_mlp.log 2>&1
python scripts/eval_suite.py --system x4dq_mlp --ckpt runs/x4dq_mlp/best.pt --mode full > logs/eval_x4dq_mlp.log 2>&1
python scripts/eval_suite.py --system x4dq_mlp_csr --ckpt runs/x4dq_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_x4dq_csr.log 2>&1
python scripts/oracle_content.py --ckpt runs/x4dq_mlp/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_x4dq_mlp.json > logs/oc_x4dq.log 2>&1
echo "### $(date) X4DQ DONE"
