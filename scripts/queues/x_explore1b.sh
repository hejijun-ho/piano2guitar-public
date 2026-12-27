# Exploration round 1, the part that does not need the ablation results (moved from lab4090 to lab5090-0, which the
# user allows us to hold long-term; started by polite.py --share once 14 GB is free). See x_explore1.sh for the
# hypotheses. H1 playability hinge (offline probe + GRPO), H4 rank / RAFT advantages, seed noise floor.
source scripts/queues/common.sh
python scripts/reward_probe.py --n 300 --ckpt runs/fin_ctx/best.pt --reward '{"play_mode":"hinge"}' --out results/reward_probe_hinge.json > logs/reward_probe_hinge.log 2>&1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
WB='"w_base":{"mel":1.0,"harm":1.0,"play":1.0}'
COMMON="--init runs/s1_simp_pz/best.pt --steps 300 --eval_every 100 --micro 16 --lr 5e-6 --beta 0 --no_ctx --style_level --style_match 0.5"
run() { name=$1; shift; grpo $name $COMMON "$@"; ev $name --ckpt runs/$name/best.pt --mode full --parts base,cond; }
run ab_full_s1    --seed 1 --reward "{$RW,$WB}"
run ab_play_hinge --reward "{$RW,$WB,\"play_mode\":\"hinge\"}"
run ab_adv_rank   --adv_mode rank --reward "{$RW,$WB}"
run ab_adv_raft   --adv_mode raft --reward "{$RW,$WB}"
echo "### $(date) QUEUE DONE"
