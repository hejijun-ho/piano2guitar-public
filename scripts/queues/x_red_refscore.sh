# 12-25: score each system's guitar against the REDUCED piano's rule content (MA_E_<lv>/CA_E_<lv>), user request.
#   bash scripts/queues/x_red_refscore.sh "<name>=<ckpt>:<reduce> ..."
source scripts/queues/common.sh
conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for spec in $1; do
  n=${spec%%=*}; r=${spec#*=}; ck=${r%:*}; lv=${r##*:}
  python scripts/e2e_audio.py --n 30 --bars 32 --modes midi --melody_midi --melody_ckpt runs/melody_ext5bp/best.pt \
    --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --beam 2 --G 8 --oct 1.0 --ref_reduce outer,beg \
    --ckpt $ck --reduce $lv --work work/refscore_$n --out results/e2e30_refred_$n.json > logs/e2e30_refred_$n.log 2>&1
done
echo "### REFSCORE DONE $(date)"
