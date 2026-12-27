# Round 8 (lab4090, small model beside dq3): chord recogniser robust to transcription. 12-13: on audio input the
# clean-trained learned chords do not help (CA_h .854 rule -> .841 learned), unlike clean MIDI (+.057). Fine-tune
# chord_e200_d384_c256 on clean + Basic Pitch transcribed POP909 (oracle tempo), select on mean(clean, transcribed) dev.
source scripts/queues/common.sh
python scripts/train_chord.py --name chord_bp --d 384 --layers 8 --heads 8 --dropout 0.2 --ctx 256 --epochs 30 \
  --lr 1e-4 --init runs/chord_e200_d384_c256/best.pt --bp_data data/processed/bp_pop909.pkl > logs/chord_bp.log 2>&1
echo "### $(date) CHORDBP DONE"
