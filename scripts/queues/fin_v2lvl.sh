source scripts/queues/common.sh
grpo fin_v2lvl --init $S1 --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0.01 --style_match 0.5 --style_level --reward '{"mel_strict":0.5,"harm_chordrec":1.0}'
ev fin_v2lvl_800 --ckpt runs/fin_v2lvl/step800.pt --mode full --parts base,cond
ev fin_v2lvl --ckpt runs/fin_v2lvl/best.pt --mode full
ev fin_v2lvl_last --ckpt runs/fin_v2lvl/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
