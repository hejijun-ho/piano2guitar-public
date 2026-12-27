# fin_tmel_s3k collapsed after +1000 steps (beta 0: KL to the start explodes, clipfrac rises, dev MA .93 -> .62).
# Same continuation with linear lr decay to 0.
source scripts/queues/common.sh
until [ "$(grep -c "QUEUE DONE" logs/q_lab2_next.log)" = "2" ]; do sleep 60; done
grpo fin_tmel_s3k_d --init runs/fin_tmel_s/last.pt --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --lr_decay --beta 0 --no_ctx --style_match 0.5 --style_level --p_lmel 0.5 --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_tmel_s3k_d --ckpt runs/fin_tmel_s3k_d/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_tmel_s3k_d/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_tmel_s3k_d.json
echo "### $(date) QUEUE DONE"
