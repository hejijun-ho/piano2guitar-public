# Round 8 (lab4090): redo of the lmel_5bp08 experiments. The first attempt (tmeldq5 / x4tmel5) silently trained
# WITHOUT learned melodies: precompute_lmel featurized with feat=1 while ext5bp uses feat=2 (KeyError below_max),
# and the runner fell back to no lmel. Fixed both (precompute uses the extractor's feat; runner raises if P2G_LMEL
# is set but missing). tmeldq line first (best learned-input robustness), then the x4 line.
source scripts/queues/common.sh
python scripts/precompute_lmel.py runs/melody_ext5bp/best.pt 0.08 _5bp08 pop909 > logs/lmel_5bp08.log 2>&1 || exit 1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
for pair in "tmeldq5b_mlp runs/tmeldq_mlp/best.pt" "x4tmel5b_mlp runs/x4tmel_mlp/last.pt"; do
  set -- $pair
  P2G_LMEL=_5bp08 $G --name $1 --init $2 --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --p_lmel 0.5 --diff_target \
     --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/$1.log 2>&1
  python scripts/eval_suite.py --system $1 --ckpt runs/$1/best.pt --mode full > logs/eval_$1.log 2>&1
  python scripts/eval_suite.py --system ${1}_csr --ckpt runs/$1/best.pt --parts cond --n_cond 1000 > logs/eval_${1}_csr.log 2>&1
  python scripts/oracle_content.py --ckpt runs/$1/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_$1.json > logs/oc_$1.log 2>&1
  echo "### $1 DONE $(LC_ALL=C date)"
done
echo "### LMEL5 DONE $(LC_ALL=C date)"
