# lab4090, inference beside dq3 GRPO: beam x G8 (budget 16 / 32 generations per segment vs G8 = 8)
source scripts/queues/common.sh
python scripts/join_eval.py --ckpt runs/mlp8k8/best.pt --modes ctx_join_oct1_b2g8,ctx_join_oct1_b4g8 --tag _beam2_mlp8k8 > logs/join_beam2.log 2>&1
echo "### $(date) BEAM2 DONE"
