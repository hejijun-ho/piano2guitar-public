# lab5090-0 (12-16, <=50%): listener-term rerank sweep (what round-1 listeners rewarded: melody on top, source rhythm,
# fewer notes). Clean MIDI with annotated melody + chords (= listening-test input), 30 songs, default model, beam 2 x G 8.
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export PATH=$HOME/bin_ffmpeg:$PATH P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.45 TF_FORCE_GPU_ALLOW_GROWTH=true
C="--n 30 --bars 32 --work out/e2e_lis --ckpt runs/tmeldq5_llc/best.pt --beam 2 --oct 1.0"
python scripts/e2e_audio.py $C --G 8 --modes midi,midi_b2,midi_b1 --out results/lis_base.json > logs/lis_base.log 2>&1
python scripts/e2e_audio.py $C --G 8 --modes midi --lis '{"top":1,"sync":1,"npq":0.3}' --out results/lis_a.json > logs/lis_a.log 2>&1
python scripts/e2e_audio.py $C --G 8 --modes midi --lis '{"top":2,"sync":2,"npq":0.6}' --out results/lis_b.json > logs/lis_b.log 2>&1
python scripts/e2e_audio.py $C --G 16 --modes midi --lis '{"top":2,"sync":2,"npq":0.6}' --out results/lis_b16.json > logs/lis_b16.log 2>&1
echo "### LIS DONE $(LC_ALL=C date)"
