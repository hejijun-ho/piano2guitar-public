# Phase 2b, GRPO hyper-parameters one factor at a time around the confirmed base (no R_play, z-score advantages,
# 300 steps; reference = ab_no_play / ab_no_play_s1). Split: lab5090-1 (borrowed; every run under polite.py, killed
# and restarted if anyone else starts on the GPU) runs PART=1, lab4090 runs PART=2 after its best-of-N job.
source scripts/queues/common.sh
PART=${PART:-1}
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
BASE="--init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --beta 0 --no_ctx --style_level"
W=""; [ "$PART" = 1 ] && W="python scripts/queues/polite.py --"
run() { name=$1; shift; echo "### $(date) grpo $name"; $W $G --name $name $BASE "$@" --reward "{$RW,$NP}" > logs/$name.log 2>&1
        echo "### $(date) eval $name"; $W python scripts/eval_suite.py --system $name --ckpt runs/$name/best.pt --mode full --parts base,cond > logs/eval_$name.log 2>&1; }
if [ "$PART" = 1 ]; then
  run p2_lr1e5   --lr 1e-5 --style_match 0.5
  run p2_lr3e6   --lr 3e-6 --style_match 0.5
  run p2_sm025   --lr 5e-6 --style_match 0.25
else
  until grep -q "QUEUE DONE" logs/q_explore1.log 2>/dev/null; do sleep 120; done
  run p2_sm1     --lr 5e-6 --style_match 1.0
  run p2_temp12  --lr 5e-6 --style_match 0.5 --temperature 1.2
  run p2_g16p16  --lr 5e-6 --style_match 0.5 --G 16 --prompts 16
fi
echo "### $(date) QUEUE DONE"
