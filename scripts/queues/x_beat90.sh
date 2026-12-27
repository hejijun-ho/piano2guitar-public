# lab4090 (polite --share): beat diagnostic on the 90-song set (renders cached in out/e2e_audio90): where does the
# remaining oracle - smooth8 gap (MA .032) come from - bar-phase errors, tempo octave errors, or residual jitter?
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true
python scripts/queues/polite.py --share 4000 --est 90 -- python scripts/beat_diag.py --n 90 --work out/e2e_audio90 --variants refine,refine_smooth8 \
  --out results/beat_diag90.json > logs/beat_diag90.log 2>&1
echo "### BEAT90 DONE $(LC_ALL=C date)"
