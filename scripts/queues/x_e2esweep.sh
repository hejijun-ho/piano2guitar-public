# lab4090 (inference beside GRPO): full-pipeline variants to locate the CA / density cost of learned melodies.
# Each: 30 songs, clean MIDI + rendered audio, learned chords, beam 2 x G8. Pass "name ckpt thr" triples as args.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e; cd ~/mir-project
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
while [ $# -ge 3 ]; do
  python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt $2 \
    --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr $3 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e30_fp_$1.json > logs/e2e30_fp_$1.log 2>&1
  echo "### $1 DONE $(LC_ALL=C date)"; shift 3
done
echo "### E2ESWEEP DONE $(LC_ALL=C date)"
