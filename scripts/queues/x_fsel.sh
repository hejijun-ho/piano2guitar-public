# lab4090 (12-24): partial timing reduction - grids from constant tempo to raw tracker beats, scored on extracted
# content; dev (40 songs) to fit the selector, test (16, same songs as e2e_unsteady) to check it.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_beat; cd ~/mir-project
export P2G_MEM_FRACTION=0.3 TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for sp in "dev 40" "test 16"; do set -- $sp
  python scripts/queues/polite.py --share 8000 --est 45 -- python scripts/front_select.py --split $1 --n $2 \
    --work out/front_select_$1 --out results/front_select_$1.json > logs/front_select_$1.log 2>&1 || echo "### fsel $1 FAILED"
done
echo "### FSEL DONE $(LC_ALL=C date)"
