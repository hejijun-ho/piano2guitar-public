source scripts/queues/common.sh
ev fin_simple_nokl_rerank --ckpt runs/fin_simple_nokl/best.pt --mode full --rerank 4 --parts base,cond
echo "### $(date) indep"; python scripts/indep_difficulty.py --ckpt runs/fin_simple_nokl/best.pt --name final > logs/indep_final.log 2>&1
echo "### $(date) QUEUE DONE"
