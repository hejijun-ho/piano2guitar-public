source scripts/queues/common.sh
grpo a4_basereward --init $S1 $ABL --no_task_rewards
ev a4_basereward --ckpt runs/a4_basereward/last.pt --mode full --parts base,cond
grpo a2_noaug --init runs/s1_noaug/best.pt $ABL
ev a2_noaug --ckpt runs/a2_noaug/last.pt --mode full --parts base,cond
grpo rd2_play_local --init $S1 $ABL --reward '{"play_mode": "local"}'
ev rd2_play_local --ckpt runs/rd2_play_local/last.pt --mode full --parts base,cond
grpo rd5_no_transpose --init $S1 $ABL --reward '{"mel_transpose": false}'
ev rd5_no_transpose --ckpt runs/rd5_no_transpose/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
