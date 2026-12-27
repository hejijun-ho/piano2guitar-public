cd ~/mir-project
until grep -q "LLC DONE" logs/q_llc.log; do sleep 60; done
bash scripts/queues/x_e2esweep.sh tmeldq7_t08 runs/tmeldq7_mlp/best.pt 0.08
echo "### E2E7 DONE $(LC_ALL=C date)"
