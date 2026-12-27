# Inference temperature sweep (eval only): lower T reduces per-sample variance (int-level CSR, worst-of-G)
source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/q_long_tmel.log 2>/dev/null; do sleep 120; done
for T in 0.7 0.85; do
  ev fin_simple_nokl_T$T --ckpt runs/fin_simple_nokl/best.pt --mode full --parts base,cond --temperature $T
  ev fin_tmel_s_T$T --ckpt runs/fin_tmel_s/best.pt --mode full --parts base,cond --temperature $T
done
echo "### $(date) QUEUE DONE"
