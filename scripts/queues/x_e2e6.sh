cd ~/mir-project
until grep -q "E2E5B DONE" logs/q_e2e5b.log; do sleep 60; done
bash scripts/queues/x_e2esweep.sh tmeldq6_t08 runs/tmeldq6_mlp/best.pt 0.08
echo "### E2E6 DONE $(LC_ALL=C date)"
