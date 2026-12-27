# Melody extractor context length (MIDI-BERT-Piano uses 512-token sequences; ours saw 4 bars). Same model as
# melody_ext2_f1 (best test F1), windows of 4 / 8 / 16 bars, training windows overlap by 3/4. Reports note F1 and the
# MIDI-BERT per-note melody accuracy (skyline 78.2 %, ext3 91.9 % on our test; MIDI-BERT 97.1 % on its split).
# lab5090-1, borrowed: each run waits for an idle GPU and is killed (and later restarted) as soon as anyone else
# starts a GPU process (polite.py).
source scripts/queues/common.sh
M="python scripts/queues/polite.py -- python scripts/train_melody.py --feat 1 --d 384 --layers 6 --epochs 12 --lams 0,0.5"
$M --ctx_bars 4  --train_stride 1 --bs 64 --name mel_c4  > logs/mel_c4.log 2>&1
$M --ctx_bars 8  --train_stride 2 --bs 32 --name mel_c8  --max_notes 768  > logs/mel_c8.log 2>&1
$M --ctx_bars 16 --train_stride 4 --bs 16 --name mel_c16 --max_notes 1280 > logs/mel_c16.log 2>&1
echo "### $(date) QUEUE DONE"
