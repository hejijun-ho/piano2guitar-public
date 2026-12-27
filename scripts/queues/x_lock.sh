source scripts/queues/common.sh
until grep -q DONE logs/join_eval.log 2>/dev/null; do sleep 60; done
ev fin_lock --ckpt runs/fin_simple_nokl/best.pt --mode full --lock --parts base,cond
echo "### $(date) QUEUE DONE"
