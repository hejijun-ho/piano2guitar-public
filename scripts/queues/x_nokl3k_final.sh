# New default fin_nokl3k: best-of-4 rerank eval and whole-song seam check with the CLI default seam handling.
source scripts/queues/common.sh
ev fin_nokl3k_rerank --ckpt runs/fin_nokl3k/best.pt --mode full --rerank 4
python scripts/join_eval.py --ckpt runs/fin_nokl3k/best.pt --modes indep,ctx_join_oct --tag _nokl3k > logs/join_nokl3k.log 2>&1
echo "### $(date) QUEUE DONE"
