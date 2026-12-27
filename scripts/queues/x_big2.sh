# lab5090-0 (long-term, --share beside msuff): continue the 206M run. At equal steps it is far ahead of the 85M
# p4_lr1e5_mlp (step 2000 dev T1 CA .873 vs .806; step 1000-2000 curve still rising), so extend 3000 -> 6000 steps
# (fresh AdamW, same lr / anchor) and run the full test eval + large CSR + oracle content (E / Lc inputs).
source scripts/queues/common.sh
until grep -q "BIG DONE" logs/q_big.log; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
python scripts/queues/polite.py --share 26000 -- $G --name big_lr1e5_6k --init runs/big_lr1e5/last.pt --steps 3000 --save_steps 1000,2000,3000 --lr 1e-5 --eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200 --reward "{$RW,$NP}" > logs/big_lr1e5_6k.log 2>&1
python scripts/queues/polite.py --share 12000 -- python scripts/eval_suite.py --system big_lr1e5_6k --ckpt runs/big_lr1e5_6k/best.pt --mode full > logs/eval_big_lr1e5_6k.log 2>&1
python scripts/queues/polite.py --share 12000 -- python scripts/eval_suite.py --system big_lr1e5_6k_csr --ckpt runs/big_lr1e5_6k/best.pt --parts cond --n_cond 1000 > logs/eval_big_6k_csr.log 2>&1
python scripts/queues/polite.py --share 12000 -- python scripts/oracle_content.py --ckpt runs/big_lr1e5_6k/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_6k.json > logs/oc_big_6k.log 2>&1
echo "### $(date) BIG2 DONE"
