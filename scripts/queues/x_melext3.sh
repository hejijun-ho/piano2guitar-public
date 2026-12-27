# Melody extractor v3: v2 + stronger regularisation (v2 overfits: train loss .01, dev peaks at epoch 5)
source scripts/queues/common.sh
echo "### $(date) melext3"
python scripts/train_melody.py --feat 2 --d 384 --layers 6 --train_stride 1 --epochs 10 --dropout 0.3 --wd 0.05 --lams 0,1,2 --name melody_ext3 > logs/melody_ext3.log 2>&1
echo "### $(date) QUEUE DONE"
