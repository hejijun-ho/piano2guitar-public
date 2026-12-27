# lab5090-0 (12-16): difficulty levels vs listener features. Round 1: listeners could barely order beg/int/adv
# (fully ordered .39) and the three levels had the same note count. Does the condition change density at all, and
# does a level-dependent density term (npq weight high for beg, 0 for adv) separate them? 30 songs, clean MIDI.
source scripts/queues/common.sh
until grep -q "LIS DONE" logs/q_lis.log; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export PATH=$HOME/bin_ffmpeg:$PATH P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.45 TF_FORCE_GPU_ALLOW_GROWTH=true
C="--n 30 --bars 32 --work out/e2e_lisd --ckpt runs/tmeldq5_llc/best.pt --beam 2 --oct 1.0 --G 8 --modes midi"
for lv in beg int adv; do
  python scripts/e2e_audio.py $C --cond "{\"diff\":\"$lv\"}" --out results/lisd_$lv.json > logs/lisd_$lv.log 2>&1
done
python scripts/e2e_audio.py $C --cond '{"diff":"beg"}' --lis '{"top":2,"sync":2,"npq":1.5}' --out results/lisd_beg_lis.json > logs/lisd_beg_lis.log 2>&1
python scripts/e2e_audio.py $C --cond '{"diff":"int"}' --lis '{"top":2,"sync":2,"npq":0.6}' --out results/lisd_int_lis.json > logs/lisd_int_lis.log 2>&1
python scripts/e2e_audio.py $C --cond '{"diff":"adv"}' --lis '{"top":2,"sync":2,"npq":0.0}' --out results/lisd_adv_lis.json > logs/lisd_adv_lis.log 2>&1
echo "### LISD DONE $(LC_ALL=C date)"
