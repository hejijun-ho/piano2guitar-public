# lab4090 (after e2es2). beat_diag (12-14): the refined grid is near-oracle on most songs (median beat error 6-10 ms,
# bar phase right) yet those songs still lose MA .05-.12 vs oracle beats. Suspect: refine back-extends the grid by
# whole bars, so the score gets empty leading bar(s) and every 4-bar window shifts by a bar vs the oracle run.
#   audio_oracle_pad1 : oracle grid + 1 empty leading bar  -> does a bar offset alone cost MA?
#   audio_refine_trim : refined grid with empty leading bars removed -> the fix
source scripts/queues/common.sh
while tmux has-session -t e2es2 2>/dev/null; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/e2e_audio.py --n 30 --bars 32 --modes audio_oracle_pad1,audio_refine_trim --ckpt runs/tmeldq5_llc/best.pt \
  --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e30_grid_llc.json > logs/e2e30_grid_llc.log 2>&1
echo "### GRID DONE $(LC_ALL=C date)"
