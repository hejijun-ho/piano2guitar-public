# Melody-density decoupling: Stage-1 melody thinning + GRPO on learned-extractor melodies with cover-F1 melody reward
source scripts/queues/common.sh
python scripts/train_stage1.py --name s1_tmel --init $S1 --capo 0 --pianoize 0.5 --p_oct 0.7 --p_simplify 0.5 \
    --p_tmel 0.5 --gaps_name gaps_stride1 --lr 1e-4 --warmup 200 --steps 4000 --eval_every 1000 > logs/s1_tmel.log 2>&1
grpo fin_tmel --init runs/s1_tmel/best.pt --steps 1500 --save_steps 800 --eval_every 200 --lr 5e-6 --beta 0 --no_ctx \
    --style_match 0.5 --style_level --p_lmel 0.5 --reward '{"mel_strict":1.0,"mel_cover":true,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev fin_tmel --ckpt runs/fin_tmel/best.pt --mode full
python scripts/oracle_content.py --ckpt runs/fin_tmel/best.pt --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_tmel.json
echo "### $(date) QUEUE DONE"
