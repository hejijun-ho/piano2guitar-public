# Phase 2c: is the lr 1e-5 gain (CA .548 -> .625 at 300 steps, div .617 -> .544) seed-robust? lab5090-1, borrowed.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
W="python scripts/queues/polite.py --"
n=p2_lr1e5_s1
echo "### $(date) grpo $n"; $W $G --name $n --init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --beta 0 --no_ctx --style_level --lr 1e-5 --style_match 0.5 --seed 1 --reward "{$RW,$NP}" > logs/$n.log 2>&1
echo "### $(date) eval $n"; $W python scripts/eval_suite.py --system $n --ckpt runs/$n/best.pt --mode full --parts base,cond > logs/eval_$n.log 2>&1
echo "### $(date) QUEUE DONE"
