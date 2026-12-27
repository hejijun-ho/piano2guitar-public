# lab5090-1 (borrowed, polite.py): after e_mlp, the large CSR test of its step-1000 checkpoint = control for dq_mlp.
source scripts/queues/common.sh
until grep -q "E DONE" logs/q_e.log; do sleep 60; done
python scripts/queues/polite.py -- python scripts/eval_suite.py --system e_mlp1k_csr --ckpt runs/e_mlp/step1000.pt --parts cond --n_cond 1000 > logs/eval_e_mlp1k_csr.log 2>&1
echo "### $(date) ECSR DONE"
