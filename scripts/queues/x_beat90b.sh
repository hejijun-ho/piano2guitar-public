# lab4090: the remaining oracle - smooth8 MA gap (.032) is the same for bar-phase-right and -wrong songs, so it is not
# bar phase. Measure what the arranger actually sees: share of transcribed onsets that snap to a different 1/12 slot
# than on the oracle grid (after the best whole-beat offset), for refine / refine_smooth8.
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true
python scripts/queues/polite.py --share 4000 --est 90 -- python scripts/beat_diag.py --n 90 --work out/e2e_audio90 --variants refine,refine_smooth8 \
  --out results/beat_diag90b.json > logs/beat_diag90b.log 2>&1
echo "### BEAT90B DONE $(LC_ALL=C date)"
