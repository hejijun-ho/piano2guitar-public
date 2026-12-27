# Round 8 (lab4090, beside lc_mlp; small model): melody extractor robust to transcription noise.
# Diagnosis 12-13: melody_ext3 on Basic-Pitch transcriptions picks far fewer notes (6.9 vs skyline 22.5 per window)
# and end-to-end MA_h drops .489 -> .329. Fine-tune ext3 with synthetic Basic-Pitch-like noise (drops, harmonic
# ghosts, onset jitter); select on mean(clean dev, noisy dev).
source scripts/queues/common.sh
python scripts/train_melody.py --feat 2 --d 384 --layers 6 --train_stride 1 --epochs 4 --lr 1e-4 --bs 32 --dropout 0.3 \
  --wd 0.05 --lams 0,1,2 --noise_aug 2 --init runs/melody_ext3/best.pt --name melody_ext4n > logs/melody_ext4n.log 2>&1
echo "### $(date) MELNOISE DONE"
