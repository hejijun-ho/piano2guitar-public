# lab5090-1 (borrowed, polite.py): tmel_mlp, moved here because lab5090-2 went unreachable at ~04:40 with it queued.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
python scripts/queues/polite.py -- $G --name tmel_mlp --init runs/s1_tmel/best.pt --steps 3000 --save_steps 1000,2000,3000 --lr 5e-6 $COMMON --p_lmel 0.5 --reward "{$RW,$NP}" > logs/tmel_mlp.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmel_mlp --ckpt runs/tmel_mlp/best.pt --mode full > logs/eval_tmel_mlp.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/tmel_mlp/best.pt --melody_ckpt runs/melody_ext3/best.pt --out results/oracle_content_tmel_mlp.json > logs/oc_tmel_mlp.log 2>&1
echo "### $(date) TMEL DONE"
