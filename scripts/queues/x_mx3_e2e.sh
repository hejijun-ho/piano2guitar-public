# End-to-end with the v3 melody extractor for the long-trained models
source scripts/queues/common.sh
MX=runs/melody_ext3/best.pt
python scripts/oracle_content.py --ckpt runs/fin_nokl3k/best.pt --melody_ckpt $MX --out results/oracle_content_nokl3k_mx2.json > logs/oc_nokl3k_mx2.log 2>&1
python scripts/oracle_content.py --ckpt runs/fin_tmel_s3k_d/best.pt --melody_ckpt $MX --out results/oracle_content_tmel_s3k_d_mx2.json > logs/oc_tmel_s3k_d_mx2.log 2>&1
echo "### $(date) QUEUE DONE"
