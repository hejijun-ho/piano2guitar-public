# Phase 2a, reward form (lab5090-0, shared with msuff via polite.py --share). Confirmed at 300 steps on 2 seeds:
#   no R_play    CA .486/.487 -> .548/.539 (MA, mel_P, idiom unchanged; r_play .93 -> .91; beg CSR -.04)
#   rank adv     CA .486/.487 -> .515/.511 (div -.02 on seed 1, adv CSR noisy)
# Physical reading: the effort cost anti-correlates with harmonic content (more chord tones = more effort), so
# "easier is better" buys sparseness; the hinge at R=.9 (p75 real tab) sits exactly where harmony-rich outputs are
# (.91), so it still pushes back. Here: both gains together, a looser hinge, a down-weighted R_play.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
COMMON="--init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --lr 5e-6 --beta 0 --no_ctx --style_level --style_match 0.5"
run() { name=$1; shift; grpo $name $COMMON "$@"; ev $name --ckpt runs/$name/best.pt --mode full --parts base,cond; }
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
run p2_np_rank    --adv_mode rank --reward "{$RW,$NP}"
run p2_np_rank_s1 --adv_mode rank --seed 1 --reward "{$RW,$NP}"
run p2_hinge80    --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":1.0},\"play_mode\":\"hinge\",\"play_hinge\":0.8}"
run p2_play03     --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.3}}"
echo "### $(date) QUEUE DONE"
