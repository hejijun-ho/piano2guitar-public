source scripts/queues/common.sh
ST="python scripts/train_stage1.py --init runs/s1_noaug/best.pt --capo 0 --gaps_name gaps_stride1 --lr 1e-4 --warmup 200 --steps 10000 --eval_every 1000 --bs 16 --accum 2"
echo "### $(date) stage1 s1_draft"
$ST --name s1_draft --p_draft 0.8 --p_simplify 0.5 --pianoize 0.5 --p_oct 0.7 > logs/s1_draft.log 2>&1
ev s1_draft_mask --ckpt runs/s1_draft/best.pt --mode full --parts base,cond
echo "### $(date) stage1 s1_pseudo"
$ST --name s1_pseudo --p_pseudo 0.6 --pianoize 0.5 --p_oct 0.7 --p_simplify 0.5 > logs/s1_pseudo.log 2>&1
ev s1_pseudo_mask --ckpt runs/s1_pseudo/best.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
