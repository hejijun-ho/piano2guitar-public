source scripts/queues/common.sh
ev a5_grpo_only --ckpt runs/a5_grpo_only/last.pt --mode full --parts base,cond
grpo ours_h --init $S1 --steps 1500 --save_steps 800 --reward '{"w_base": {"mel": 1.0, "harm": 1.0, "play": 1.0, "tex": 0.6, "idiom": 0.2}}'
ev ours_h --ckpt runs/ours_h/best.pt --mode full
echo "### $(date) QUEUE DONE"
