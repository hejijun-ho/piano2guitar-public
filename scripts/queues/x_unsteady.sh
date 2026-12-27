# lab4090 (12-23): unsteady (beginner-like) timing, end to end - current front ends vs PM2S (MIDI) and beat_this
# (audio), with true-beat oracles. Env p2g_beat = clone of p2g_e2e + beat_this, torchaudio, mir_eval; PM2S in ~/ext.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_beat; cd ~/mir-project
export P2G_MEM_FRACTION=0.3 TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
while ! ls ~/.cache/torch/hub/checkpoints/beat_this-final0.ckpt >/dev/null 2>&1; do sleep 30; done
python scripts/queues/polite.py --share 8000 --est 120 -- python scripts/e2e_unsteady.py --n 16 --bars 32 \
  --out results/e2e_unsteady.json > logs/e2e_unsteady.log 2>&1 || echo "### UNSTEADY FAILED"
echo "### UNSTEADY DONE $(LC_ALL=C date)"
