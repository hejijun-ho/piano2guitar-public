# 12-25 (user idea): train on the REDUCED piano. Prompt = melody / chords extracted from a beginner-style reduction of
# the piano (p2g/reduce.py level $1, always: --p_reduce 1), reward still against the ORIGINAL piano's content (same
# learned-melody / learned-chord choice as the control). Everything else = tmeldq5_llc (x_llc.sh), the control.
# GPU policy: <= 50% of the card (P2G_MEM_FRAC), pause 10 min after <= 170 min (--time_budget + --resume).
# Then 30-song full-pipeline e2e (MIDI) with the same reduction at inference, plus the control with / without it.
#   bash scripts/queues/x_red.sh outer     (one level per host)
source scripts/queues/common.sh
LV=$1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_LMEL=_5bp08 P2G_REDUCE=$LV P2G_MEM_FRAC=0.5
while :; do
  $G --name red_$LV --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON --micro 8 \
     --p_lmel 0.5 --p_lchord 0.5 --p_reduce 1.0 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" \
     --resume --time_budget 170 >> logs/red_$LV.log 2>&1
  rc=$?; [ $rc -eq 75 ] || break
  echo "### pause 10 min $(date)"; sleep 600
done
echo "### TRAIN red_$LV rc=$rc $(date)"; sleep 600
conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
E2E="python scripts/e2e_audio.py --n 30 --bars 32 --modes midi --melody_midi --melody_ckpt runs/melody_ext5bp/best.pt \
  --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt --beam 2 --G 8 --oct 1.0"
$E2E --ckpt runs/red_$LV/best.pt --reduce $LV --out results/e2e30_red_${LV}.json > logs/e2e30_red_${LV}.log 2>&1
$E2E --ckpt runs/tmeldq5_llc/best.pt --reduce $LV --out results/e2e30_llc_inf_${LV}.json > logs/e2e30_llc_inf_${LV}.log 2>&1
echo "### X_RED $LV DONE $(date)"
