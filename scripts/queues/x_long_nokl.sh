# Control: the final system continued for 1500 more steps with the same recipe
source scripts/queues/common.sh
grpo fin_nokl3k --init runs/fin_simple_nokl/best.pt --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0 --no_ctx --style_match 0.5 --style_level --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_nokl3k --ckpt runs/fin_nokl3k/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_nokl3k/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_nokl3k.json
echo "### $(date) QUEUE DONE"
