# Round 7: --masked_lp removed the collapse (Round 4 §11-12). Now: is the fixed recipe a scalable one?
#   PART=EVAL  lab5090-1 (borrowed): whole songs + end-to-end vs human for the new candidate x3_mlp_s1 (8.8k steps),
#              illegal-mass diagnostics on its checkpoints; then beta 0 + masked lp from Stage 1, 6000 steps
#              (is the anchor still needed at all once the leak is gone?)
#   PART=LR    lab5090-0: anchor + masked lp from Stage 1 at lr 1e-5, 6000 steps (does the stable recipe allow 2x lr?)
#   PART=X4    lab4090: x3_mlp continued 9k -> 12k (does chord accuracy keep rising?)
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp"
A="--beta 0.01 --kl_clip 5 --ref_reset 200"
MX=runs/melody_ext3/best.pt
if [ "$PART" = EVAL ]; then
  python scripts/join_eval.py --ckpt runs/x3_mlp_s1/best.pt --modes indep,ctx_join_oct1 --tag _x3_mlp_s1 > logs/join_x3_mlp_s1.log 2>&1
  python scripts/oracle_content.py --ckpt runs/x3_mlp_s1/best.pt --melody_ckpt $MX --out results/oracle_content_x3_mlp_s1_mx3.json > logs/oc_x3_mlp_s1.log 2>&1
  python scripts/diag_stability.py --out results/diag_stability_mlp.json \
    --ckpts mlp_7k=runs/x3_mlp_s1/step1000.pt,mlp_8k=runs/x3_mlp_s1/step2000.pt,mlp_9k=runs/x3_mlp_s1/step3000.pt > logs/diag_mlp.log 2>&1
  grpo p4_b0_mlp --init runs/s1_simp_pz/best.pt --steps 6000 --save_steps 2000,4000,6000 --lr 5e-6 --beta 0 $COMMON --reward "{$RW,$NP}"
  ev p4_b0_mlp --ckpt runs/p4_b0_mlp/best.pt --mode full
elif [ "$PART" = LR ]; then
  grpo p4_lr1e5_mlp --init runs/s1_simp_pz/best.pt --steps 6000 --save_steps 2000,4000,6000 --lr 1e-5 $A $COMMON --reward "{$RW,$NP}"
  ev p4_lr1e5_mlp --ckpt runs/p4_lr1e5_mlp/best.pt --mode full
else
  until grep -q "x3_mlp DONE" logs/q_x3mlp.log; do sleep 60; done
  grpo x4_mlp --init runs/x3_mlp/step3000.pt --steps 3000 --save_steps 1000,2000,3000 --lr 5e-6 $A $COMMON --reward "{$RW,$NP}"
  ev x4_mlp --ckpt runs/x4_mlp/best.pt --mode full
fi
echo "### $(date) PART $PART DONE"
