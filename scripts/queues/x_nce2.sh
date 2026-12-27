# lab4090 (12-22): InfoNCE round 2. Round 1 (x_nce) was solved almost at once (cos_pos .90, cos_neg ~0) and gave no
# behaviour gain, likely because both views share condition/context tokens. Here view B is content only (--nce_bare).
source scripts/queues/common.sh
export P2G_MEM_FRACTION=0.45 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S1="python scripts/train_stage1.py --init runs/s1_simp_pz/best.pt --steps 4000 --warmup 200 --lr 1e-4 --bs 8 --accum 4 \
  --eval_every 1000 --n_eval 128 --gaps_name gaps_stride1 --capo 0 --p_oct 0.7 --p_simplify 0.5 --p_tmel 0.5"
for run in "nceb01_s0 --seed 0 --nce 0.1 --nce_bare" "nceb01_s1 --seed 1 --nce 0.1 --nce_bare"; do
  set -- $run; name=$1; shift
  python scripts/queues/polite.py --share 11000 --est 25 -- $S1 --name $name "$@" > logs/$name.log 2>&1 || echo "### $name FAILED"
done
echo "### NCE2 DONE $(LC_ALL=C date)"
