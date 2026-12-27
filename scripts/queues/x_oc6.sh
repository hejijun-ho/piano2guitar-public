# lab5090-0 (<=50%): LLc oracle content of llc6 and tmeldq5_llc with ext6_big@.05 melodies.
source scripts/queues/common.sh
export P2G_MEM_FRACTION=0.45
for m in llc6 tmeldq5_llc; do
  python scripts/queues/polite.py --share 16000 --est 30 -- python scripts/oracle_content.py --ckpt runs/$m/best.pt --melody_ckpt runs/melody_ext6_big/best.pt --melody_thr 0.05 \
    --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_${m}_llc_e6.json > logs/oc_${m}_e6.log 2>&1
done
echo "### OC6 DONE $(LC_ALL=C date)"
