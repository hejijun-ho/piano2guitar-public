# lab5090-0 (back to "use when free": a classmate holds it now -> polite.py waits, yields immediately if anyone needs it).
# The 206M extension was stopped at ~step 2735/3000 (12-13, GPU handed over); its best.pt (dev-selected) is final.
# Evaluate it like every default candidate: full test, large CSR, oracle content (E / Lc / LLc inputs).
source scripts/queues/common.sh
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_lr1e5_6k --ckpt runs/big_lr1e5_6k/best.pt --mode full > logs/eval_big_lr1e5_6k.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_lr1e5_6k_csr --ckpt runs/big_lr1e5_6k/best.pt --parts cond --n_cond 1000 > logs/eval_big_6k_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_lr1e5_6k/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_6k.json > logs/oc_big_6k.log 2>&1
echo "### BIG3 DONE $(LC_ALL=C date)"
