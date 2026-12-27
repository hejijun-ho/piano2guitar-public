# Exploration round 1, lab4090 part (after the reward ablations): best-of-N scaling.
#  H2 does the rule reward keep tracking human-referenced quality as it is optimised harder (proxy vs MA/CA vs human)?
#  H3 does RL widen or narrow what Stage 1 can produce (coverage@N)?
# The rest of round 1 (hinge, rank / RAFT, seed noise) runs on lab5090-0: x_explore1b.sh.
source scripts/queues/common.sh
until grep -q "QUEUE DONE" logs/q_abl3.log 2>/dev/null; do sleep 120; done
python scripts/bon_scaling.py --ckpts s1=runs/s1_simp_pz/best.pt,fin_ctx=runs/fin_ctx/best.pt,ab_full=runs/ab_full/best.pt --n 200 --K 32 > logs/bon_scaling.log 2>&1
echo "### $(date) QUEUE DONE"
