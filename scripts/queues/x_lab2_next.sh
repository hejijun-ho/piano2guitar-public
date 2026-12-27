# lab2 follow-up queue (lab0 GPU taken by another user, lab1 unreachable): after nokl3k + extractor runs
source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/q_long_nokl.log 2>/dev/null && grep -q "QUEUE DONE" logs/q_melext2.log 2>/dev/null \
      && grep -q "QUEUE DONE" logs/q_melext3.log 2>/dev/null; do sleep 120; done
# end to end with the best extractor on dev (v2 or v3)
MX=$(python -c "import json;a=json.load(open('results/melody_ext2.json'))['dev_F1'];b=json.load(open('results/melody_ext3.json'))['dev_F1'];print('runs/melody_ext3/best.pt' if b>a else 'runs/melody_ext2/best.pt')")
echo "### $(date) e2e with $MX"
python scripts/oracle_content.py --ckpt runs/fin_tmel_s/best.pt --melody_ckpt $MX --out results/oracle_content_tmel_s_mx2.json > logs/oc_tmel_mx2.log 2>&1
python scripts/oracle_content.py --ckpt runs/fin_simple_nokl/best.pt --melody_ckpt $MX --out results/oracle_content_final_mx2.json > logs/oc_final_mx2.log 2>&1
bash scripts/queues/x_long_tmel.sh
for T in 0.7 0.85; do
  ev fin_simple_nokl_T$T --ckpt runs/fin_simple_nokl/best.pt --mode full --parts base,cond --temperature $T
  ev fin_tmel_s_T$T --ckpt runs/fin_tmel_s/best.pt --mode full --parts base,cond --temperature $T
done
echo "### $(date) QUEUE DONE"
