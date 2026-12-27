# Round 8 (lab5090-1, borrowed, polite.py): close the extractor train/test gap. tmel models were trained on melodies
# from melody_ext (thr .30) but the best inference setup is ext5bp @ thr .08 (e2e sweep). Recompute the POP909
# learned melodies with ext5bp @ .08 and continue tmeldq_mlp 1500 steps on them (--p_lmel 0.5).
source scripts/queues/common.sh
python scripts/precompute_lmel.py runs/melody_ext5bp/best.pt 0.08 _5bp08 pop909 > logs/lmel_5bp08.log 2>&1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_5bp08 python scripts/queues/polite.py -- $G --name tmeldq5_mlp --init runs/tmeldq_mlp/last.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --p_lmel 0.5 --diff_target \
   --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/tmeldq5_mlp.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq5_mlp --ckpt runs/tmeldq5_mlp/best.pt --mode full > logs/eval_tmeldq5.log 2>&1
python scripts/queues/polite.py -- python scripts/eval_suite.py --system tmeldq5_mlp_csr --ckpt runs/tmeldq5_mlp/best.pt --parts cond --n_cond 1000 > logs/eval_tmeldq5_csr.log 2>&1
echo "### TMELDQ5 DONE $(LC_ALL=C date)"
