# Second seeds for the two candidate gains of the 300-step ablations (lab5090-0, shared with msuff):
#  ab_no_play  CA .486 -> .548 (playability reward removed)      ab_adv_rank  CA .486 -> .515 (rank advantages)
# seed spread of ab_full (seed 0 vs 1) is ~.001 on MA/CA but up to .07 on adv CSR, so each gain needs a 2nd seed.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
COMMON="--init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --lr 5e-6 --beta 0 --no_ctx --style_level --style_match 0.5 --seed 1"
run() { name=$1; shift; grpo $name $COMMON "$@"; ev $name --ckpt runs/$name/best.pt --mode full --parts base,cond; }
run ab_no_play_s1  --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}}"
run ab_adv_rank_s1 --adv_mode rank --reward "{$RW,\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":1.0}}"
echo "### $(date) QUEUE DONE"
