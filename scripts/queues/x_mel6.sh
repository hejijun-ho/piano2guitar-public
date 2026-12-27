# Round 8 (lab4090, after the e2e queue): the full pipeline is now capped by the melody extractor (deployment-input
# MA .78 vs .93 with the human melody). Two extractor variants, both on clean + real-transcription windows:
#   ext6_ctx8 : 8-bar context (repetition / phrase structure helps decide which line is the tune), max_notes 768
#   ext6_big  : d 512, 8 layers, same 4-bar context
# then 30-song full-pipeline e2e with the default arranger (tmeldq5_llc) at thresholds .05 / .08 / .15.
source scripts/queues/common.sh
until grep -q "E2E7 DONE" logs/q_e2e7.log; do sleep 60; done
python scripts/train_melody.py --feat 2 --d 384 --layers 6 --ctx_bars 8 --max_notes 768 --train_stride 1 --epochs 8 --lr 2e-4 --bs 16 \
  --dropout 0.3 --wd 0.05 --lams 0,1 --bp_data data/processed/bp_pop909.pkl --name melody_ext6_ctx8 > logs/melody_ext6_ctx8.log 2>&1
python scripts/train_melody.py --feat 2 --d 512 --layers 8 --train_stride 1 --epochs 8 --lr 2e-4 --bs 32 \
  --dropout 0.3 --wd 0.05 --lams 0,1 --bp_data data/processed/bp_pop909.pkl --name melody_ext6_big > logs/melody_ext6_big.log 2>&1
echo "### MEL6 TRAIN DONE $(LC_ALL=C date)"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for mel in melody_ext6_ctx8 melody_ext6_big; do for thr in 0.05 0.08 0.15; do
  python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt runs/tmeldq5_llc/best.pt \
    --melody_ckpt runs/$mel/best.pt --melody_thr $thr --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e30_fp_llc_${mel}_t$thr.json > logs/e2e30_fp_llc_${mel}_t$thr.log 2>&1
done; done
echo "### MEL6 DONE $(LC_ALL=C date)"
