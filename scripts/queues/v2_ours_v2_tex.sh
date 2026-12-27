source scripts/queues/common.sh
FAST='--lr 5e-6 --beta 0.01 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo ours_v2_tex --init runs/s1_tex/best.pt --steps 1500 --save_steps 800  $FAST
ev ours_v2_tex --ckpt runs/ours_v2_tex/best.pt --mode full
ev ours_v2_tex_last --ckpt runs/ours_v2_tex/last.pt --mode full
echo "### $(date) QUEUE DONE"
