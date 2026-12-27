# Round 8 (P0/P1 of docs/experiment_notes.md §3): learned chords inside RL, and the 206M model on the stable recipe.
#   lc_mlp   lab4090    mlp8k8 + 2000 steps, prompt chords AND R_harm reference = learned chords (--p_lchord 1)
#   e_mlp    lab5090-1  same continuation with E chords (control at equal steps; borrowed GPU, polite.py)
#   big_lr1e5 lab5090-0 206M Stage 1 (s1_big_simp_pz) + 3000 steps, stable recipe; compare p4_lr1e5_mlp dev curve
# Then oracle_content with --chord_ckpt (inputs E / Lc / H, scored against the human annotations).
# usage: PART=LC|E|BIG bash scripts/queues/x_lc.sh
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
CX=runs/chord_e200_d384_c256/best.pt
if [ "$PART" = LC ]; then
  grpo lc_mlp --init runs/mlp8k8/best.pt --steps 2000 --save_steps 1000,2000 --lr 5e-6 $COMMON --p_lchord 1.0 --eval_lchord --reward "{$RW,$NP}"
  python scripts/oracle_content.py --ckpt runs/lc_mlp/best.pt --chord_ckpt $CX --out results/oracle_content_lc_mlp.json > logs/oc_lc_mlp.log 2>&1
  ev lc_mlp --ckpt runs/lc_mlp/best.pt --mode full
elif [ "$PART" = E ]; then
  python scripts/queues/polite.py -- $G --name e_mlp --init runs/x3_mlp_s1/best.pt --steps 2000 --save_steps 1000,2000 --lr 5e-6 $COMMON --reward "{$RW,$NP}" > logs/e_mlp.log 2>&1
  python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/e_mlp/best.pt --chord_ckpt $CX --out results/oracle_content_e_mlp.json > logs/oc_e_mlp.log 2>&1
  python scripts/queues/polite.py -- python scripts/eval_suite.py --system e_mlp --ckpt runs/e_mlp/best.pt --mode full > logs/eval_e_mlp.log 2>&1
else
  python scripts/queues/polite.py --share 26000 -- $G --name big_lr1e5 --init runs/s1_big_simp_pz/best.pt --steps 3000 --save_steps 1000,2000,3000 --lr 1e-5 --eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200 --reward "{$RW,$NP}" > logs/big_lr1e5.log 2>&1
  ev big_lr1e5 --ckpt runs/big_lr1e5/best.pt --mode full
fi
echo "### $(date) $PART DONE"
