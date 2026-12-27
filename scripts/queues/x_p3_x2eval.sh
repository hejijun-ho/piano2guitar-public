# p3_lr5e6_x2: the dev score (base + CSR) is flat from +200 steps (1.36-1.37, noise) while dev CA keeps rising
# (.791 -> .880) and diversity slowly falls (.506 -> .465), so best.pt = step 1000. Evaluate the end point too
# (standard suite + whole songs) to see what the flat selection score hides. lab4090.
source scripts/queues/common.sh
ev p3_lr5e6_x2_s3000 --ckpt runs/p3_lr5e6_x2/step3000.pt --mode full
python scripts/join_eval.py --ckpt runs/p3_lr5e6_x2/best.pt --modes ctx_join_oct1 --tag _p3_x2 > logs/join_p3_x2.log 2>&1
python scripts/join_eval.py --ckpt runs/p3_lr5e6_x2/step3000.pt --modes ctx_join_oct1 --tag _p3_x2_s3000 > logs/join_p3_x2_s3000.log 2>&1
echo "### $(date) QUEUE DONE"
