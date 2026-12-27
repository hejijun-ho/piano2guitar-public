source scripts/queues/common.sh
ev ours_big_h --ckpt runs/ours_big_h/best.pt --mode full
ev b3_rerank --ckpt $S1 --mode full --rerank 4
grpo a5_grpo_only --init random $ABL
ev a5_grpo_only --ckpt runs/a5_grpo_only/last.pt --mode full --parts base,cond
grpo rd1_mel_positional --init $S1 $ABL --reward '{"melody_mode": "positional"}'
ev rd1_mel_positional --ckpt runs/rd1_mel_positional/last.pt --mode full --parts base,cond
grpo rd3_play_fretcount --init $S1 $ABL --reward '{"play_mode": "local_fret"}'
ev rd3_play_fretcount --ckpt runs/rd3_play_fretcount/last.pt --mode full --parts base,cond
grpo rd7_mult --init $S1 $ABL --reward '{"compose": "mult"}'
ev rd7_mult --ckpt runs/rd7_mult/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
