# Round 8 (lab4090, after the beam eval): difficulty target, take 2.
# Bug found 12-13: with --diff_target the T2 cond carries "dq", so the per-level style matching (set(c) == {"diff"})
# silently switched OFF for T2 in dq_mlp -> its result (int +.058 / adv -.033 / beg -.033 vs e_mlp step 1000, denser
# beg 3.63) mixes the target with "no style matching". Fixed in train_grpo.py. Two 1000-step runs from mlp8k8 (= x3_mlp_s1 best):
#   dq3q_mlp  pure quantile target (dq_mlp with style matching back on)   -> isolates the target
#   dq3h_mlp  hybrid (band x in-band quantile shaping)
source scripts/queues/common.sh
until grep -q "BEAM DONE" logs/q_beam.log; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
for v in quantile:dq3q_mlp hybrid:dq3h_mlp; do
  m=${v%%:*}; n=${v#*:}
  $G --name $n --init runs/mlp8k8/best.pt --steps 1000 --save_steps 1000 --lr 5e-6 $COMMON --diff_target \
     --reward "{$RW,\"diff_mode\":\"$m\",$NP}" > logs/$n.log 2>&1
  python scripts/eval_suite.py --system ${n}_csr --ckpt runs/$n/step1000.pt --parts cond --n_cond 1000 > logs/eval_${n}_csr.log 2>&1
done
echo "### $(date) DQ3 DONE"
