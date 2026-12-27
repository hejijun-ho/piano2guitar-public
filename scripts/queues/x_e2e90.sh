# lab4090 (polite --share). Window sweep: +-8 beats is best (w4 +.011, w8 +.022, w16 +.007 MA vs refine; run-to-run
# noise ~.01). Confirm on a 3x larger set (all usable test songs, up to 90): refine vs refine_smooth8 vs oracle.
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/queues/polite.py --share 6000 --est 120 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes audio_refine,audio_refine_smooth8,audio_oracle \
  --work out/e2e_audio90 --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e90_beats_llc.json > logs/e2e90_beats_llc.log 2>&1
echo "### E2E90 DONE $(LC_ALL=C date)"
