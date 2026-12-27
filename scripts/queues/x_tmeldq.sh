# Round 8 (lab5090-1, borrowed, polite.py): merge the two Round 8 winners - tmel_mlp_6k (robust to learned melodies,
# best H-input CA) + the x4dq recipe (quantile difficulty target, 1500 steps). Keeps --p_lmel 0.5 so the
# melody-thinning robustness is not trained away. Large CSR + oracle content (L and Lc) afterwards.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
python scripts/queues/polite.py -- $G --name tmeldq_mlp --init runs/tmel_mlp_6k/last.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --p_lmel 0.5 --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/tmeldq_mlp.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq_mlp --ckpt runs/tmeldq_mlp/best.pt --mode full > logs/eval_tmeldq.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq_mlp_csr --ckpt runs/tmeldq_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_tmeldq_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/tmeldq_mlp/best.pt --melody_ckpt runs/melody_ext3/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_tmeldq_mlp.json > logs/oc_tmeldq.log 2>&1
echo "### $(date) TMELDQ DONE"
