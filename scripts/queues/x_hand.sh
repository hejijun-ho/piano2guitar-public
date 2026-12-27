# Clipped T3 hand reward (Pixel Reasoner, Wang et al. 2025, eq. 10: constraint terms act only while violated).
# Under hand constraints mlp8k8 drops to D ~.34 and diversity ~.25 even for span80_fret7, ~beginner level, CA -.03
# vs T1: R_hand = exp(-effort) keeps rewarding extra ease (over-satisfaction). Same recipe as x_ssr.sh (no replay).
#   NAME=hand_hinge HM=hinge    effort up to the p75 real-tab level is free
#   NAME=hand_ok    HM=ok       feasibility only
#   NAME=hand_rb    HM=hinge ARGS="--rb_alpha 0.5 --rb_H 0.3 --rb_dmin 0.54"
#                   + rate-gated bonus (eq. 10): pays feasible D >= d_q33 samples only while their per-prompt rate
#                   is < .3 (Stage 1 starts at ~.35-.47; mlp8k8 ends near 0), so it acts as a floor against the trap
#   NAME=hand_rb2   HM=hinge ARGS="--rb_alpha 0.5 --rb_H 0.3 --rb_metric tc --rb_tc 0.95"
#                   same bonus, indicator = tone coverage >= .95 (D was gamed by moving up the neck under span60)
source scripts/queues/common.sh
RW="\"mel_strict\":1.0,\"harm_chordrec\":1.0,\"hand_mode\":\"${HM:-hinge}\""
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
grpo $NAME --init ${INIT:-runs/s1_simp_pz/best.pt} --steps ${STEPS:-3000} --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
  --lr 1e-5 --beta 0.01 --kl_clip 5 --ref_reset 200 --masked_lp --style_match 0.5 --style_level --reward "{$RW,$NP}" $ARGS
ev $NAME --ckpt runs/$NAME/best.pt --mode full
echo "### $(date) $NAME DONE"
