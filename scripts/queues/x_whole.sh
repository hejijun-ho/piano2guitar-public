# Whole-song / extractor / lock experiments (README "Whole songs, melody fidelity against humans, melody lock")
source scripts/queues/common.sh
python scripts/train_melody.py > logs/train_melody.log 2>&1
python scripts/oracle_content.py --out results/oracle_content.json
python scripts/oracle_content.py --melody_ckpt runs/melody_ext/best.pt --out results/oracle_content_L.json
python scripts/oracle_content.py --melody_ckpt runs/melody_ext/best.pt --lock --out results/oracle_content_L_lock.json
ev fin_lock --ckpt runs/fin_simple_nokl/best.pt --mode full --lock --parts base,cond
python scripts/join_eval.py --modes indep,fixcapo,join,ctx,ctx_join
python scripts/join_eval.py --modes oct,join_oct --tag _oct
python scripts/join_eval.py --modes ctx_oct,ctx_join_oct --tag _ctxoct
echo "### $(date) QUEUE DONE"
