# Round 8 P1 on the BORROWED lab5090-2 (both GPUs in ONE polite.py group, so they yield together the moment anyone
# else starts a GPU process; polite then waits for 10 free minutes and reruns from scratch).
#   GPU0  dq_mlp: mlp8k8 + 1000 steps with the continuous difficulty target (diff_mode quantile, --diff_target);
#         compare e_mlp step1000 (same recipe, band reward) on a large CSR test (n_cond 1000)
#   GPU1  large CSR test (n_cond 1000, G 8) for the default and the candidates; full test eval of p4_b0_mlp
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
cat > /tmp/p2g_dq_jobs.sh <<EOS
cd ~/mir-project
(CUDA_VISIBLE_DEVICES=0 $G --name dq_mlp --init runs/x3_mlp_s1/best.pt --steps 1000 --save_steps 1000 --lr 5e-6 $COMMON \
   --diff_target --reward '{$RW,"diff_mode":"quantile",$NP}' > logs/dq_mlp.log 2>&1 && \
 CUDA_VISIBLE_DEVICES=0 python scripts/eval_suite.py --system dq_mlp_csr --ckpt runs/dq_mlp/step1000.pt --parts cond --n_cond 1000 > logs/eval_dq_mlp_csr.log 2>&1) &
(for s in mlp8k8:runs/x3_mlp_s1/best.pt p4_lr1e5_mlp:runs/p4_lr1e5_mlp/best.pt x4_mlp:runs/x4_mlp/best.pt; do
   CUDA_VISIBLE_DEVICES=1 python scripts/eval_suite.py --system \${s%%:*}_csr --ckpt \${s#*:} --parts cond --n_cond 1000 > logs/eval_\${s%%:*}_csr.log 2>&1
 done
 CUDA_VISIBLE_DEVICES=1 python scripts/eval_suite.py --system p4_b0_mlp --ckpt runs/p4_b0_mlp/best.pt --mode full > logs/eval_p4_b0_mlp.log 2>&1) &
wait
EOS
python scripts/queues/polite.py -- bash /tmp/p2g_dq_jobs.sh
echo "### $(date) DQ DONE"
