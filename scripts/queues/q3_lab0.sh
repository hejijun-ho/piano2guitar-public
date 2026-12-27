source scripts/queues/common.sh
V2='"mel_strict": 0.5, "harm_chordrec": 0.5'
# RL on the draft-refinement Stage 1: the draft (B2) is in the prompt, chordrec rewards copying its harmony
grpo rw_draft --init runs/s1_draft/best.pt $ABL --micro 16 --reward "{$V2}"
ev rw_draft --ckpt runs/rw_draft/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
