# Round 8 (lab5090-1, polite): after the seed replicate, llc_p1 = tmeldq5_mlp + 1500 steps with ONLY deployment
# inputs (p_lmel 1.0, p_lchord 1.0; tmeldq5_llc used .5/.5). Does a full shift to learned inputs buy LLc / e2e, or
# does losing the clean-input half hurt difficulty control?
source scripts/queues/common.sh
until grep -q "TMELDQ5S2 DONE" logs/q_tmeldq5s2.log; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_5bp08 python scripts/queues/polite.py -- $G --name llc_p1 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --resume \
  --lr 5e-6 $COMMON --p_lmel 1.0 --p_lchord 1.0 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/llc_p1.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system llc_p1_csr --ckpt runs/llc_p1/best.pt --parts cond --n_cond 1000 > logs/eval_llc_p1_csr.log 2>&1
echo "### LLCP1 DONE $(LC_ALL=C date)"
