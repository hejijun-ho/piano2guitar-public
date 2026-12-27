# lab5090-0 (12-15, half-card rule): msuff runs ~8 GB E3m2 jobs first; meanwhile msuff at 0.3 and our small evals at 0.2 of the card.
# Then (after logs/MSUFF_E3M2_DONE exists) our GRPO beside msuff's R0 batch (msuff 0.27): ours at 0.2 with --micro 4
# (hard cap 12-15: mir + msuff <= 50% of the card incl. CUDA contexts): llc6 (ext6_big@.05 melodies), llc_s3 (seed 3).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 4 --gen_chunk 64 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_MEM_FRACTION=0.2
# (big_llc_c evals done 01:57; 12-15 09:15 relaunch with --gen_chunk 64 after the first 0.2 attempt OOMed in rollouts)
: python scripts/queues/polite.py --share 7000 --est 30 -- python scripts/eval_suite.py --system big_llc_c_csr --ckpt runs/big_llc_c/best.pt --parts cond --n_cond 1000 > logs/eval_big_llc_c_csr.log 2>&1
: python scripts/queues/polite.py --share 7000 --est 30 -- python scripts/oracle_content.py --ckpt runs/big_llc_c/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_big_llc_c_llc.json > logs/oc_big_llc_c.log 2>&1
echo "### BIGCEVAL DONE $(LC_ALL=C date)"
until [ -f logs/MSUFF_E3M2_DONE ]; do sleep 60; done
export P2G_MEM_FRACTION=0.2
for spec in "llc6 _6big05 1"; do set -- $spec
  P2G_LMEL=$2 python scripts/queues/polite.py --share 7000 --est 170 -- $G --name $1 --seed $3 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --resume \
    --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/$1.log 2>&1
  python scripts/queues/polite.py --share 7000 --est 40 -- python scripts/eval_suite.py --system $1_csr --ckpt runs/$1/best.pt --parts cond --n_cond 1000 > logs/eval_$1_csr.log 2>&1
  echo "### $1 DONE $(LC_ALL=C date)"
done
echo "### L0 DONE $(LC_ALL=C date)"
