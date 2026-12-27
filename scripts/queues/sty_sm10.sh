source scripts/queues/common.sh
FAST='--lr 5e-6 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo sm10 --init $S1 $ABL $FAST --beta 0.01 --style_match 1.0
ev sm10 --ckpt runs/sm10/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
