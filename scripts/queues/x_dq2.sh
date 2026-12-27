# Round 8 on the BORROWED lab5090-2 (one polite.py group for both GPUs, yields together):
#   GPU0 dq2_mlp: hybrid difficulty reward (band x in-band quantile shaping); dq_mlp (pure quantile) gained int CSR
#        .842 -> .877 but lost adv .950 -> .865 (large CSR test, n_cond 1000). 1000 steps + large CSR.
#   GPU1 tmel_mlp: current reward recipe on the melody-thinning Stage 1 with learned-melody prompts (moved here from
#        lab4090 to start earlier); 3000 steps, full test eval, oracle_content with melody_ext3.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
cat > /tmp/p2g_dq2_jobs.sh <<EOS
cd ~/mir-project
(CUDA_VISIBLE_DEVICES=0 $G --name dq2_mlp --init runs/x3_mlp_s1/best.pt --steps 1000 --save_steps 1000 --lr 5e-6 $COMMON \
   --diff_target --reward '{$RW,"diff_mode":"hybrid",$NP}' > logs/dq2_mlp.log 2>&1 && \
 CUDA_VISIBLE_DEVICES=0 python scripts/eval_suite.py --system dq2_mlp_csr --ckpt runs/dq2_mlp/step1000.pt --parts cond --n_cond 1000 > logs/eval_dq2_mlp_csr.log 2>&1) &
(CUDA_VISIBLE_DEVICES=1 $G --name tmel_mlp --init runs/s1_tmel/best.pt --steps 3000 --save_steps 1000,2000,3000 --lr 5e-6 $COMMON --p_lmel 0.5 \
   --reward '{$RW,$NP}' > logs/tmel_mlp.log 2>&1 && \
 CUDA_VISIBLE_DEVICES=1 python scripts/eval_suite.py --system tmel_mlp --ckpt runs/tmel_mlp/best.pt --mode full > logs/eval_tmel_mlp.log 2>&1 && \
 CUDA_VISIBLE_DEVICES=1 python scripts/oracle_content.py --ckpt runs/tmel_mlp/best.pt --melody_ckpt runs/melody_ext3/best.pt --out results/oracle_content_tmel_mlp.json > logs/oc_tmel_mlp.log 2>&1) &
wait
EOS
python scripts/queues/polite.py -- bash /tmp/p2g_dq2_jobs.sh
echo "### $(date) DQ2 DONE"
