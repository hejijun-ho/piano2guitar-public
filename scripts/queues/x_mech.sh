# Why does beta-0 GRPO collapse? (Round 4 §8: the same continuation without the KL anchor collapses at +1600-1800
# while the policy gets noisier: group reward std .04 -> .30, diversity .44 -> .70.)
# Hypothesis: the reward is mostly saturated, so many groups are near-tied; dividing by each group's tiny std blows
# sub-noise differences up to unit-scale advantages and the policy random-walks along directions no reward term
# pins down. If so, removing that amplification should remove the collapse WITHOUT an anchor.
# All runs: continuation of p3_lr5e6 step 3000, same reward / lr as p3_lr5e6_x2(_b0), beta 0, 3000 steps.
#   NAME=m_bnorm_b0  ARGS="--adv_norm batch"                one std over the batch (Dr. GRPO, scale kept)
#   NAME=m_floor_b0  ARGS="--adv_norm floor --std_floor .05" group std floored at about the mean group std
#   NAME=p3_lr5e6_x2_b0_s1 ARGS="--seed 1"                   replicate of the collapsing control
#   NAME=m_bnorm_kl  ARGS="--adv_norm batch --beta 0.01 --kl_clip 5 --ref_reset 200"  stacked with the anchor
#   NAME=p3_lr5e6_x3 INIT=runs/p3_lr5e6_x2/step3000.pt ARGS="--beta 0.01 --kl_clip 5 --ref_reset 200"  anchored 6k -> 9k
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
grpo $NAME --init ${INIT:-runs/p3_lr5e6/step3000.pt} --steps ${STEPS:-3000} --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
  --lr 5e-6 --beta 0 --style_match 0.5 --style_level --reward "{$RW,$NP}" $ARGS
ev $NAME --ckpt runs/$NAME/best.pt --mode full
echo "### $(date) $NAME DONE"
# Round 5 (the anchored 6k -> 9k run collapsed at +1600; precursors: window-KL and clip-fraction spikes ~150 steps
# earlier, i.e. single updates moving a few tokens a lot). From p3_6k, anchored, 2400 steps:
#   NAME=x3_s1 ARGS="<anchor> --seed 1"            does the collapse reproduce (now with gnorm / lr_max / lr_big logs)
#   NAME=x3_dc ARGS="<anchor> --dual_clip 3"       bound negative-advantage tokens (dual-clip PPO)
#   NAME=x3_b2 ARGS="<anchor> --adam_b2 0.999"     rare-weight Adam spikes
# Round 6: the accumulating quantity is probability on grammar-illegal tokens under the full-vocabulary softmax
# (scripts/diag_stability.py: mean .002 at Stage 1 -> .014 at 6k -> .55 after collapse; p99 .03 -> .52 -> 1.0).
#   NAME=b0_mlp ARGS="--masked_lp"  (INIT default = p3_lr5e6 step 3000)        does it remove the beta-0 collapse?
#   NAME=x3_mlp INIT=runs/p3_lr5e6_x2/step3000.pt ARGS="<anchor> --masked_lp"   anchored, past 7.6k?
