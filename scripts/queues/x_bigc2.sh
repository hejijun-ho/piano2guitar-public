# lab5090-0, agreed with the msuff session (12-14): after BIGEVAL, msuff gets lab5090-0 for its ~9 GPU-h gate pilot.
# This continuation waits (plain bash loop, no polite.py process) until msuff creates logs/MSUFF_RELEASED, then
# continues big_llc from step 1800 (1200 steps) and evaluates it.
source scripts/queues/common.sh
until [ -f logs/MSUFF_RELEASED ]; do sleep 60; done
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
P2G_LMEL=_5bp08 python scripts/queues/polite.py -- $G --name big_llc_c --init runs/big_llc/last.pt --steps 1200 --save_steps 1200 --resume --lr 1e-5 \
   --eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200 \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/big_llc_c.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system big_llc_c_csr --ckpt runs/big_llc_c/best.pt --parts cond --n_cond 1000 > logs/eval_big_llc_c_csr.log 2>&1
python scripts/queues/polite.py -- python scripts/oracle_content.py --ckpt runs/big_llc_c/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_llc_c_llc.json > logs/oc_big_llc_c.log 2>&1
echo "### BIGC DONE $(LC_ALL=C date)"
