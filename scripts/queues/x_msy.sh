# lab4090 (12-23): InfoNCE retry with timing-front-end errors. messy() = content after an imperfect beat tracker
# (16th-off onsets, lost notes, chord changes a beat early/late). Arms (s1_tmel recipe, bs 8 x 4, seed 0):
#   msy_ctl  CE with messy() inputs (p .3)                 - augmentation alone
#   msy_nce  same + InfoNCE, view B = content-only, pianoized + messy()
# Then score Stage-1 checkpoints (incl. round-1 control nce_ctl_s0) on simulated unsteady playing (e2e_unsteady).
source scripts/queues/common.sh
export P2G_MEM_FRACTION=0.45 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S1="python scripts/train_stage1.py --init runs/s1_simp_pz/best.pt --steps 4000 --warmup 200 --lr 1e-4 --bs 8 --accum 4 \
  --eval_every 1000 --n_eval 128 --gaps_name gaps_stride1 --capo 0 --p_oct 0.7 --p_simplify 0.5 --p_tmel 0.5 --seed 0"
for run in "msy_ctl --p_messy 0.3" "msy_nce --p_messy 0.3 --nce 0.1 --nce_bare --nce_messy"; do
  set -- $run; name=$1; shift
  python scripts/queues/polite.py --share 11000 --est 30 -- $S1 --name $name "$@" > logs/$name.log 2>&1 || echo "### $name FAILED"
done
conda activate p2g_beat
export P2G_MEM_FRACTION=0.3 TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for ck in nce_ctl_s0 msy_ctl msy_nce; do
  python scripts/queues/polite.py --share 8000 --est 60 -- python scripts/e2e_unsteady.py --ckpt runs/$ck/best.pt --n 16 \
    --bars 32 --levels clean,beginner --modes midi_pm2s,audio_beatthis,midi_oracle --work out/e2e_unsteady_$ck \
    --out results/e2e_unsteady_s1_$ck.json > logs/e2e_unsteady_$ck.log 2>&1 || echo "### eval $ck FAILED"
done
echo "### MSY DONE $(LC_ALL=C date)"
