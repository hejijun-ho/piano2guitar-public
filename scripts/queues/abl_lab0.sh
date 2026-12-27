source scripts/queues/common.sh
until grep -q 'QUEUE DONE' logs/queue_sty_kl03.log; do sleep 60; done
FAST='--lr 5e-6 --beta 0.01 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo va4_notask $ABL --init $S1 $FAST --no_task_rewards --micro 16
ev va4_notask --ckpt runs/va4_notask/last.pt --mode full --parts base,cond
grpo vnoctx $ABL --init $S1 $FAST --no_ctx --micro 16
ev vnoctx --ckpt runs/vnoctx/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
