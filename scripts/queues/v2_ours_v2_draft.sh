source scripts/queues/common.sh
FAST='--lr 5e-6 --beta 0.01 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo ours_v2_draft --init runs/s1_draft/best.pt --steps 1500 --save_steps 800 --micro 16 $FAST
ev ours_v2_draft --ckpt runs/ours_v2_draft/best.pt --mode full
ev ours_v2_draft_last --ckpt runs/ours_v2_draft/last.pt --mode full
echo "### $(date) QUEUE DONE"
