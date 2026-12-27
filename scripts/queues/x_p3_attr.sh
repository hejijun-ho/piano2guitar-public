# Which part of the Phase-3 recipe removes the late degradation? Every beta-0 continuation so far degraded 800-1200
# steps in; p3_lr5e6_x2 (continuation of p3_lr5e6 step 3000 with the moving KL anchor) is still improving at +1400.
# Single-factor control: the same continuation WITHOUT the anchor (beta 0, no clip, no reference reset), same reward
# (no R_play), same lr / seed. Degrades -> the anchor is the cause; does not -> the reward change is.
# lab5090-0 (shared with msuff via polite.py --share).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
grpo p3_lr5e6_x2_b0 --init runs/p3_lr5e6/step3000.pt --steps 3000 --eval_every 200 --save_steps 1000,2000,3000 --micro 16 \
  --lr 5e-6 --beta 0 --style_match 0.5 --style_level --reward "{$RW,$NP}"
ev p3_lr5e6_x2_b0 --ckpt runs/p3_lr5e6_x2_b0/best.pt --mode full
echo "### $(date) QUEUE DONE"
