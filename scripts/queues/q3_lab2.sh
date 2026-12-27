source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/queue_redo2.log; do sleep 60; done
ST="python scripts/train_stage1.py --init runs/s1_noaug/best.pt --capo 0 --gaps_name gaps_stride1 --lr 1e-4 --warmup 200 --steps 10000 --eval_every 1000 --bs 16 --accum 2"
# texture condition: simplified targets are labelled tex_thin, so the default (tex_full) prompt asks for real density
echo "### $(date) stage1 s1_tex"
$ST --name s1_tex --tex_cond 1 --p_simplify 0.5 --pianoize 0.5 --p_oct 0.7 > logs/s1_tex.log 2>&1
ev s1_tex_mask --ckpt runs/s1_tex/best.pt --mode full --parts base,cond
# aggressive RL: chordrec replaces R_harm entirely, 2.5x lr, 4x weaker KL
grpo rw_fast --init $S1 $ABL --lr 5e-6 --beta 0.01 --reward '{"mel_strict": 0.5, "harm_chordrec": 1.0}'
ev rw_fast --ckpt runs/rw_fast/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
