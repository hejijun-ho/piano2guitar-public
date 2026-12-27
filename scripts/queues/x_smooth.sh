# lab4090 (polite --share: another user's ~15 GB job shares the 4090). Beat smoothing fixed most of the audio-path loss
# (refine_smooth8 - refine: MA +.022 +- .005, CA +.026 +- .009). Window sweep: +-4 and +-16 beats (8 already run).
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/queues/polite.py --share 6000 --est 60 -- python scripts/e2e_audio.py --n 30 --bars 32 --modes audio_refine_smooth4,audio_refine_smooth16 \
  --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e30_smooth_llc.json > logs/e2e30_smooth_llc.log 2>&1
echo "### SMOOTH DONE $(LC_ALL=C date)"
