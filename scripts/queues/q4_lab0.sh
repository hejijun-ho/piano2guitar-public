source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/queue_q3_lab0.log; do sleep 60; done
V2='"mel_strict": 0.5, "harm_chordrec": 0.5'
# RL from the texture-conditioned Stage 1 (denser, more guitar-like, but weaker melody) with reward v2
grpo rw_tex --init runs/s1_tex/best.pt $ABL --micro 16 --reward "{$V2}"
ev rw_tex --ckpt runs/rw_tex/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
