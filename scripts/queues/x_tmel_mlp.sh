# Round 8 (lab4090, after the beam eval): the current reward recipe (mlp8k8) on top of the melody-thinning Stage 1,
# with learned-melody prompts half the time. Why: mlp8k8 collapses to near-empty bars when the prompt melody comes
# from a learned extractor (sparser than skyline; 12-13: 3 notes in a 4-bar segment, notes/quarter 1.4 vs 4.0),
# which blocks every learned-melody / audio pipeline. s1_tmel was built for exactly this (README "Whole songs" 4).
source scripts/queues/common.sh
until grep -q "BEAM DONE" logs/q_beam.log; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
$G --name tmel_mlp --init runs/s1_tmel/best.pt --steps 3000 --save_steps 1000 --lr 5e-6 $COMMON --p_lmel 0.5 \
   --reward "{$RW,$NP}" > logs/tmel_mlp.log 2>&1
python scripts/eval_suite.py --system tmel_mlp --ckpt runs/tmel_mlp/best.pt --mode full > logs/eval_tmel_mlp.log 2>&1
echo "### $(date) TMEL DONE"
