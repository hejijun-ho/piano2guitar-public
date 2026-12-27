source scripts/queues/common.sh
grpo rd7_mult --init $S1 $ABL --reward '{"compose": "mult"}'
ev rd7_mult --ckpt runs/rd7_mult/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
