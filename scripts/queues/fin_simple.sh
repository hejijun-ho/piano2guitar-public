source scripts/queues/common.sh
grpo fin_simple --init $S1 --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0.01 --no_ctx --style_match 0.5 --style_level --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_simple_800 --ckpt runs/fin_simple/step800.pt --mode full --parts base,cond
ev fin_simple --ckpt runs/fin_simple/best.pt --mode full
ev fin_simple_last --ckpt runs/fin_simple/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
