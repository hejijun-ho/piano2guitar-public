# lab5090-0 rebooted 12-14 ~13:37 and killed big_llc at step ~1950 (best = step 1400, last.pt = step 1800; no resume
# support). Evaluate best.pt as is (large CSR + LLc oracle content at the deployment threshold), then continue from
# last.pt for the remaining 1200 steps as big_llc_c (fresh Adam state; ref model resets every 200 steps anyway).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_llc_csr --ckpt runs/big_llc/best.pt --parts cond --n_cond 1000 > logs/eval_big_llc_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_llc_llc.json > logs/oc_big_llc.log 2>&1
echo "### BIGEVAL DONE $(LC_ALL=C date)"
P2G_LMEL=_5bp08 python scripts/queues/polite.py -- $G --name big_llc_c --init runs/big_llc/last.pt --steps 1200 --save_steps 1200 --lr 1e-5 \
   --eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200 \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/big_llc_c.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_llc_c_csr --ckpt runs/big_llc_c/best.pt --parts cond --n_cond 1000 > logs/eval_big_llc_c_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_llc_c/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_llc_c_llc.json > logs/oc_big_llc_c.log 2>&1
echo "### BIGC DONE $(LC_ALL=C date)"
