# Round 8 P1 (lab4090, after x_lc.sh PART=LC): whole-song beam search vs greedy at equal generation budget.
#   ctx_join_oct1 (greedy, G4) | ctx_join_oct1_g8 (greedy, G8 = budget of beam 2) | beam 2 | beam 4 ; mlp8k8, 40 songs
source scripts/queues/common.sh
until grep -q "LC DONE" logs/q_lc.log; do sleep 60; done
python scripts/join_eval.py --ckpt runs/mlp8k8/best.pt --modes ctx_join_oct1,ctx_join_oct1_g8,ctx_join_oct1_b2,ctx_join_oct1_b4 --tag _beam_mlp8k8 > logs/join_beam.log 2>&1
echo "### $(date) BEAM DONE"
