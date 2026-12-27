# fin_tmel_s was still improving at step 1500 (dev MA/CA .917/.724): continue 1500 more steps (constant lr, fresh AdamW)
source scripts/queues/common.sh
grpo fin_tmel_s3k --init runs/fin_tmel_s/last.pt --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0 --no_ctx --style_match 0.5 --style_level --p_lmel 0.5 --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_tmel_s3k --ckpt runs/fin_tmel_s3k/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_tmel_s3k/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_tmel_s3k.json
echo "### $(date) QUEUE DONE"
