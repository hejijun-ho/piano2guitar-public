source scripts/queues/common.sh
echo "### $(date) indep"; python scripts/indep_difficulty.py --ckpt runs/fin_simple/best.pt --name fin_simple > logs/indep_fin_simple.log 2>&1
echo "### $(date) QUEUE DONE"
