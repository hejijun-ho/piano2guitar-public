# lab4090 (inference beside the GRPO queue): 30-song full-pipeline e2e of the learned-melody candidate on clean MIDI
# and rendered audio - tmeldq_mlp + ext5bp @ .08 + learned chords + beam 2 x G8 (moved off the Mac, 12-14).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e; cd ~/mir-project
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt runs/tmeldq_mlp/best.pt \
  --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e30_fullpipe_tmeldq.json > logs/e2e30_fullpipe_tmeldq.log 2>&1
echo "### E2EFULL DONE $(LC_ALL=C date)"
