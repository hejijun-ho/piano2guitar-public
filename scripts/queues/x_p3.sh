# Phase 3, stable long training with the Phase-2 reward (300-step results, ab_full = .887 MA / .486 CA):
#   no R_play (CA .548/.539, 2 seeds), z-score advantages (rank adds only +.01 on top), style weight .5 (.25: idiom
#   .201; 1.0: CA .508), G 8 x 32 (16 x 16 no gain), temperature 1.0 (1.2: div and adv CSR fall).
#   lr: 1e-5 reaches MA .910 / CA .625 at 300 steps but div .544 (it mostly moves faster), 3e-6 is slower; both 5e-6
#   and 1e-5 run long here, each with a moving KL anchor (beta .01, clipped log-ratio, reference reset every 200
#   steps; st_short showed this is neutral) so they can be compared past the ~3k-step wall of beta-0 runs.
# From Stage 1, context tasks on (as fin_ctx), 3000 steps, dev-selected best.pt, snapshots every 1000 steps.
# usage: NAME=p3_lr5e6 LR=5e-6 bash scripts/queues/x_p3.sh
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
grpo $NAME --init runs/s1_simp_pz/best.pt --steps 3000 --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
  --lr $LR --beta 0.01 --kl_clip 5 --ref_reset 200 --style_match 0.5 --style_level --reward "{$RW,$NP}"
ev $NAME --ckpt runs/$NAME/best.pt --mode full
echo "### $(date) QUEUE DONE"
