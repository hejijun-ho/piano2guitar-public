source scripts/queues/common.sh
FAST='--lr 5e-6 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo sm05_lvl --init $S1 $ABL $FAST --beta 0.01 --style_match 0.5 --style_level
ev sm05_lvl --ckpt runs/sm05_lvl/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
