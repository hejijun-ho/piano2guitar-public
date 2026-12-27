# Round 8 (lab5090-2, 2 x 5090, borrow-only -> polite.py per GPU). lab5090-0 is down (big_llc lost at ~step 1500;
# its 206M checkpoints live only there) and lab4090 is shared with another user's 14.8 GB job, so:
#   GPU0: llc6   = tmeldq5_mlp + 1500 steps on ext6_big@.05 learned melodies (train/deploy match for the new extractor)
#   GPU1: llc_s3 = the default recipe (tmeldq5_llc) with --seed 3 (seed 2 runs on lab4090)
# Each then runs the large CSR. E2E runs on lab4090 (only host with the Basic Pitch env).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
run() {  # gpu name lmel extra
  export CUDA_VISIBLE_DEVICES=$1
  P2G_LMEL=$3 python scripts/queues/polite.py -- $G --name $2 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --resume \
    --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" $4 > logs/$2.log 2>&1
  python scripts/queues/polite.py -- python scripts/eval_suite.py --system $2_csr --ckpt runs/$2/best.pt --parts cond --n_cond 1000 \
    > logs/eval_$2_csr.log 2>&1
  echo "### $2 DONE $(LC_ALL=C date)"
}
run 0 llc6 _6big05 "" &
run 1 llc_s3 _5bp08 "--seed 3" &
wait
echo "### L2 DONE $(LC_ALL=C date)"
