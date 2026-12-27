# lab4090 (12-22): Stage 1 + InfoNCE auxiliary loss (guitar-derived content vs. independently pianoized view of the
# same window; other pieces in the batch = negatives). Recipe = s1_tmel (fine-tune of s1_simp_pz, 4000 steps), with
# bs 8 x accum 4 (effective 32) so two forwards fit in half the card. Control (nce 0) re-run with the same batching.
source scripts/queues/common.sh
export P2G_MEM_FRACTION=0.45 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S1="python scripts/train_stage1.py --init runs/s1_simp_pz/best.pt --steps 4000 --warmup 200 --lr 1e-4 --bs 8 --accum 4 \
  --eval_every 1000 --n_eval 128 --gaps_name gaps_stride1 --capo 0 --p_oct 0.7 --p_simplify 0.5 --p_tmel 0.5"
for run in "nce_ctl_s0 --seed 0" "nce01_s0 --seed 0 --nce 0.1" "nce_ctl_s1 --seed 1" "nce01_s1 --seed 1 --nce 0.1" \
           "nce05_s0 --seed 0 --nce 0.5"; do
  set -- $run; name=$1; shift
  python scripts/queues/polite.py --share 11000 --est 25 -- $S1 --name $name "$@" > logs/$name.log 2>&1 || echo "### $name FAILED"
done
echo "### NCE DONE $(LC_ALL=C date)"
