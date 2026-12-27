# Round 8 (lab5090-1, polite): seed replicate of the default recipe (tmeldq -> +1500 steps, seed 2). Full-pipeline
# differences between candidates are ~.01 CA with SE ~.006-.012; this measures how much of that is training-seed
# noise (model-to-model variance) before more selection decisions are made on it.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
python scripts/queues/polite.py -- $G --name tmeldq5_s2 --seed 2 --init runs/tmeldq_mlp/last.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/tmeldq5_s2.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq5_s2_csr --ckpt runs/tmeldq5_s2/best.pt --parts cond --n_cond 1000 > logs/eval_tmeldq5_s2_csr.log 2>&1
echo "### TMELDQ5S2 DONE $(LC_ALL=C date)"
