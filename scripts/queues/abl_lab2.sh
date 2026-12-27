source scripts/queues/common.sh
until grep -q 'QUEUE DONE' logs/queue_sty_sm05.log; do sleep 60; done
FAST='--lr 5e-6 --beta 0.01 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo vnokl $ABL --init $S1 --lr 5e-6 --beta 0.0 --reward '{"mel_strict":0.5,"harm_chordrec":1.0}'
ev vnokl --ckpt runs/vnokl/last.pt --mode full --parts base,cond
grpo vg4 $ABL --init $S1 $FAST --G 4 --prompts 64
ev vg4 --ckpt runs/vg4/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
