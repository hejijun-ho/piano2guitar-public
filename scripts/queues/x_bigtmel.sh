# lab5090-0 (use when free, polite.py): the 206M model is the best on rule / human inputs (T2 CA .928, Hchord .931)
# but, like every model without melody thinning, it collapses on the deployment input (LLc CA .740 vs tmeldq ~.79).
# Give it the GRPO-stage fix that worked for x4tmel: learned-melody prompts (ext5bp @ .08, p .5) + learned chords
# (p .5) + quantile difficulty target, 3000 steps. Then large CSR + oracle content at the deployment threshold.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
P2G_LMEL=_5bp08 python scripts/queues/polite.py -- $G --name big_llc --init runs/big_lr1e5_6k/best.pt --steps 3000 --save_steps 1000,2000,3000 --lr 1e-5 \
   --eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200 \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/big_llc.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_llc_csr --ckpt runs/big_llc/best.pt --parts cond --n_cond 1000 > logs/eval_big_llc_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_llc_llc.json > logs/oc_big_llc.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_lr1e5_6k/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_6k_llc.json > logs/oc_big_6k_llc.log 2>&1
echo "### BIGTMEL DONE $(LC_ALL=C date)"
