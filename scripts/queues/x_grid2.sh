# lab4090. Grid diagnostic round 2: a leading empty bar is NOT the cause (oracle_pad1 - oracle = +.010 +- .012;
# refine_trim - refine = -.004). Remaining suspects for the -.038 MA of refine vs oracle beats:
#   audio_oracle_refine : perfect grid, then refine's phase shift + bar-phase pick  -> do refine's own decisions hurt?
#   audio_refine_smooth : tracked+refined grid with beat jitter removed (local linear fit +-8 beats)
#   audio_oracle (repeat): run-to-run noise of the stochastic arranger on identical input
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/e2e_audio.py --n 30 --bars 32 --modes audio_oracle_refine,audio_refine_smooth,audio_oracle --ckpt runs/tmeldq5_llc/best.pt \
  --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e30_grid2_llc.json > logs/e2e30_grid2_llc.log 2>&1
echo "### GRID2 DONE $(LC_ALL=C date)"
