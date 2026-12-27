# lab4090: after the beat diagnostic, 30-song full-pipeline e2e of the seed replicate tmeldq5_s2 (vs tmeldq5 control).
source scripts/queues/common.sh
while tmux has-session -t beat 2>/dev/null; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt runs/tmeldq5_s2/best.pt \
  --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e30_fp_tmeldq5s2_t08.json > logs/e2e30_fp_tmeldq5s2.log 2>&1
echo "### E2ES2 DONE $(LC_ALL=C date)"
