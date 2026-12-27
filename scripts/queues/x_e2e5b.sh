# lab4090: full-pipeline e2e for the lmel-trained candidates as soon as each finishes (inference beside GRPO).
cd ~/mir-project
until grep -q "tmeldq5b_mlp DONE" logs/q_lmel5.log; do sleep 60; done
bash scripts/queues/x_e2esweep.sh tmeldq5b_t08 runs/tmeldq5b_mlp/best.pt 0.08
until grep -q "x4tmel5b_mlp DONE" logs/q_lmel5.log; do sleep 60; done
bash scripts/queues/x_e2esweep.sh x4tmel5b_t08 runs/x4tmel5b_mlp/best.pt 0.08
echo "### E2E5B DONE $(LC_ALL=C date)"
