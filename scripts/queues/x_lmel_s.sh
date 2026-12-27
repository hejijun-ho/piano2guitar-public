# Control for fin_tmel_s: same GRPO (learned-melody prompts, strict melody F1) from the original Stage 1
source scripts/queues/common.sh
grpo fin_lmel_s --init $S1 --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0 --no_ctx \
    --style_match 0.5 --style_level --p_lmel 0.5 --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_lmel_s --ckpt runs/fin_lmel_s/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_lmel_s/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_lmel_s.json
echo "### $(date) QUEUE DONE"
