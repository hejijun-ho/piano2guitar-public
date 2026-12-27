# lab4090 (polite --share). Bar phase is wrong on 28% of songs and explains the remaining CA loss (.025 on those).
# Re-pick the bar phase with the learned chord recogniser (it takes beat-in-bar position as input): 'chordconf' =
# most confident posteriors, 'chordchange' = most chord changes on downbeats. Measure bar_ok on the 90 songs first.
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true
python scripts/queues/polite.py --share 4000 --est 90 -- python scripts/beat_diag.py --n 90 --work out/e2e_audio90 --variants refine_smooth8,chordconf,chordchange \
  --out results/beat_diag90_phase.json > logs/beat_diag90_phase.log 2>&1
echo "### PHASE DONE $(LC_ALL=C date)"
