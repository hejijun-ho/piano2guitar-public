# lab4090 (12-15, <=50%): 90-song e2e of llc6 (trained on ext6_big@.05 melodies) with its matching extractor, plus the
# default tmeldq5_llc with ext6_big@.05 (separates "new extractor" from "retrained on it"). Basic Pitch at 0.35.
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.35
for spec in "llc6 llc6_e6" "tmeldq5_llc tmeldq5_llc_e6"; do set -- $spec
  python scripts/queues/polite.py --share 12500 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes midi,audio_refine_smooth8 --melody_midi \
    --work out/e2e_audio90 --ckpt runs/$1/best.pt --melody_ckpt runs/melody_ext6_big/best.pt --melody_thr 0.05 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e90_fp_$2.json > logs/e2e90_fp_$2.log 2>&1
done
echo "### E6 DONE $(LC_ALL=C date)"
