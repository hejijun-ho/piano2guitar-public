# fin_tmel used mel_cover (precision only at source-melody onsets) -> reward hacking: filler notes on top between
# melody onsets (4.6 notes/beat, strict MA .65). Same run with the strict melody F1.
source scripts/queues/common.sh
grpo fin_tmel_s --init runs/s1_tmel/best.pt --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0 --no_ctx \
    --style_match 0.5 --style_level --p_lmel 0.5 --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_tmel_s --ckpt runs/fin_tmel_s/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_tmel_s/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_tmel_s.json
echo "### $(date) QUEUE DONE"
