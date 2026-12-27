source scripts/queues/common.sh
until grep -q 'QUEUE DONE' logs/queue_sty_sm10.log; do sleep 60; done
FAST='--lr 5e-6 --beta 0.01 --reward {"mel_strict":0.5,"harm_chordrec":1.0}'
grpo va2_noaug $ABL --init runs/s1_noaug/best.pt $FAST
ev va2_noaug --ckpt runs/va2_noaug/last.pt --mode full --parts base,cond
grpo vmin_reward $ABL --init $S1 --lr 5e-6 --beta 0.01 --reward '{"mel_strict":1.0,"harm_chordrec":1.0,"w_base":{"mel":1.0,"harm":1.0,"play":1.0}}'
ev vmin_reward --ckpt runs/vmin_reward/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
