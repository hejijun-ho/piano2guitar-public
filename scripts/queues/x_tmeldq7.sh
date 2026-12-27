# Round 8 (lab5090-1, borrowed, polite.py): tmeldq5 -> tmeldq6 kept improving (CSR .927 -> .935, T2 CA .899 -> .914); does it keep lifting the full-pipeline
# MA-CA frontier, so keep going on the same recipe: +1500 steps (no learned-melody prompts), then eval + large CSR +
# full-pipeline e2e happen on lab4090 after the checkpoint is copied.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
python scripts/queues/polite.py -- $G --name tmeldq7_mlp --init runs/tmeldq6_mlp/last.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/tmeldq7_mlp.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq7_mlp --ckpt runs/tmeldq7_mlp/best.pt --mode full > logs/eval_tmeldq7.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq7_mlp_csr --ckpt runs/tmeldq7_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_tmeldq7_csr.log 2>&1
echo "### TMELDQ7 DONE $(LC_ALL=C date)"
