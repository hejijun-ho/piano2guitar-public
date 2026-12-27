source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/queue_redo1.log; do sleep 60; done
V2='"mel_strict": 0.5, "harm_chordrec": 0.5'
grpo rw_align --init $S1 $ABL --reward "{$V2}"
ev rw_align --ckpt runs/rw_align/last.pt --mode full --parts base,cond
grpo rw_center --init $S1 $ABL --reward "{$V2, \"diff_center\": true}"
ev rw_center --ckpt runs/rw_center/last.pt --mode full --parts base,cond
grpo rw_comp --init $S1 $ABL --adv_mode component --reward "{$V2, \"diff_center\": true}"
ev rw_comp --ckpt runs/rw_comp/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
