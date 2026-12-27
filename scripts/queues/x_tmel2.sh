# lab5090-1 (borrowed, polite.py): continue tmel_mlp 3000 -> 6000 steps. Its dev curve (step 1000 T1 .906 / .708)
# tracks the 85M recipe from a Stage 1 (p4 runs: ~.93 / .68 at 1000, .97 / .85+ only after ~4000), so 3000 steps
# would undersell the melody-thinning Stage 1.
source scripts/queues/common.sh
until grep -q "TMEL DONE" logs/q_tmel.log; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
python scripts/queues/polite.py -- $G --name tmel_mlp_6k --init runs/tmel_mlp/last.pt --steps 3000 --save_steps 1000,2000,3000 --lr 5e-6 $COMMON --p_lmel 0.5 --reward "{$RW,$NP}" > logs/tmel_mlp_6k.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmel_mlp_6k --ckpt runs/tmel_mlp_6k/best.pt --mode full > logs/eval_tmel_mlp_6k.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/tmel_mlp_6k/best.pt --melody_ckpt runs/melody_ext3/best.pt --out results/oracle_content_tmel_mlp_6k.json > logs/oc_tmel_mlp_6k.log 2>&1
echo "### $(date) TMEL2 DONE"
