# fin_ctx barely moved R_cont (.70 -> .72 at w_cont .3): same continuation with the continuity weight raised to 1.0.
source scripts/queues/common.sh
grpo fin_ctx_w1 --init runs/fin_nokl3k/best.pt --steps 800 --eval_every 200 --micro 16 --lr 5e-6 --beta 0 --style_match 0.5 --style_level --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0},"w_task":{"rel":1.0,"cont":1.0,"rep":0.3,"diff":0.6,"hand":0.8}}'
python scripts/join_eval.py --ckpt runs/fin_ctx_w1/best.pt --modes indep,ctx_join_oct --tag _ctx_w1 > logs/join_ctx_w1.log 2>&1
ev fin_ctx_w1 --ckpt runs/fin_ctx_w1/best.pt --mode full
echo "### $(date) QUEUE DONE"
