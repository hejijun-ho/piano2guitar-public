# Phase 3 follow-up. lab5090-0 (PART=A): whole songs + end to end vs human for p3_lr1e5 (and fin_ctx with the
# same protocol on the same host). lab4090 (PART=B): whole songs for p3_lr5e6, then continue it to 6000 steps
# (its dev score was still rising at 3000; does the moving KL anchor keep it improving past the old wall?).
source scripts/queues/common.sh
MX=runs/melody_ext3/best.pt
if [ "$PART" = A ]; then
  python scripts/join_eval.py --ckpt runs/p3_lr1e5/best.pt --modes indep,ctx_join_oct1 --tag _p3_lr1e5 > logs/join_p3_lr1e5.log 2>&1
  python scripts/oracle_content.py --ckpt runs/p3_lr1e5/best.pt --melody_ckpt $MX --out results/oracle_content_p3_lr1e5_mx3.json > logs/oc_p3_lr1e5.log 2>&1
  python scripts/oracle_content.py --ckpt runs/fin_ctx/best.pt --melody_ckpt $MX --out results/oracle_content_fin_ctx_mx3.json > logs/oc_fin_ctx.log 2>&1
else
  python scripts/join_eval.py --ckpt runs/p3_lr5e6/best.pt --modes indep,ctx_join_oct1 --tag _p3_lr5e6 > logs/join_p3_lr5e6.log 2>&1
  RW='"mel_strict":1.0,"harm_chordrec":1.0'
  NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
  grpo p3_lr5e6_x2 --init runs/p3_lr5e6/step3000.pt --steps 3000 --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
    --lr 5e-6 --beta 0.01 --kl_clip 5 --ref_reset 200 --style_match 0.5 --style_level --reward "{$RW,$NP}"
  ev p3_lr5e6_x2 --ckpt runs/p3_lr5e6_x2/best.pt --mode full
fi
echo "### $(date) QUEUE DONE"
