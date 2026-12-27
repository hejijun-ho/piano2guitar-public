# Melody extractor v2: local-context features, larger net, stride-1 training windows, Viterbi leap penalty
source scripts/queues/common.sh
echo "### $(date) melext2"
python scripts/train_melody.py --feat 2 --d 384 --layers 6 --train_stride 1 --epochs 15 --lams 0,0.25,0.5,1,2 --name melody_ext2 > logs/melody_ext2.log 2>&1
echo "### $(date) melext2_f1 (v1 features, same size/data: ablation)"
python scripts/train_melody.py --feat 1 --d 384 --layers 6 --train_stride 1 --epochs 15 --lams 0,0.5,1 --name melody_ext2_f1 > logs/melody_ext2_f1.log 2>&1
echo "### $(date) QUEUE DONE"
