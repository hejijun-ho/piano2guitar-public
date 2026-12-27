# Round 8 (lab4090, small model beside the GRPO run): melody extractor fine-tuned on REAL Basic Pitch transcriptions
# of POP909 renders (data/processed/bp_pop909.pkl, built on the Mac) + clean windows; selection and threshold on
# mean(clean dev, transcribed dev). Baseline on transcribed dev (oracle tempo): skyline F1 .511, ext3 .519 (thr .05),
# ext4n .538 (synthetic noise).
source scripts/queues/common.sh
python scripts/train_melody.py --feat 2 --d 384 --layers 6 --train_stride 1 --epochs 4 --lr 1e-4 --bs 32 --dropout 0.3 \
  --wd 0.05 --lams 0,1 --bp_data data/processed/bp_pop909.pkl --init runs/melody_ext3/best.pt --name melody_ext5bp \
  > logs/melody_ext5bp.log 2>&1
echo "### $(date) MELBP DONE"
