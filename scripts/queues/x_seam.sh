# Seam regression of fin_nokl3k (README "Round 3" section 5), run on lab4090 (one RTX 4090, 24 GB).
# 1) stronger selection terms at inference (no training); 2) GRPO continuation with the T1b/T1c context tasks
#    switched back on (no --no_ctx: 70 % of T1 prompts carry the previous segment's last bar + R_cont);
# 3) seam + standard evals of the ctx model.
source scripts/queues/common.sh
python scripts/join_eval.py --ckpt runs/fin_nokl3k/best.pt --modes ctx_join_oct,ctx_join_oct1,ctx_join2_oct1,ctx_join2_oct1_g8 --tag _nokl3k_sel > logs/join_nokl3k_sel.log 2>&1
grpo fin_ctx --init runs/fin_nokl3k/best.pt --steps 800 --eval_every 200 --micro 16 --lr 5e-6 --beta 0 --style_match 0.5 --style_level --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
python scripts/join_eval.py --ckpt runs/fin_ctx/best.pt --modes indep,ctx_join_oct,ctx_join2_oct1 --tag _ctx > logs/join_ctx.log 2>&1
ev fin_ctx --ckpt runs/fin_ctx/best.pt --mode full
echo "### $(date) QUEUE DONE"
