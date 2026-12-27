source scripts/queues/common.sh
grpo ours --init $S1 --steps 1500 --save_steps 800
ev ours --ckpt runs/ours/best.pt --mode full
ev a1_noconstr --ckpt runs/ours/best.pt --mode none
ev ours_rerank --ckpt runs/ours/best.pt --mode full --rerank 4 --parts base,cond
ev ours_800 --ckpt runs/ours/step800.pt --mode full --parts base,cond
grpo rd4_harm_binary --init $S1 $ABL --reward '{"harm_mode": "binary", "harm_align": false}'
ev rd4_harm_binary --ckpt runs/rd4_harm_binary/last.pt --mode full --parts base,cond
grpo rd6_no_tex --init $S1 $ABL --reward '{"use_tex": false}'
ev rd6_no_tex --ckpt runs/rd6_no_tex/last.pt --mode full --parts base,cond
echo "### $(date) QUEUE DONE"
