# lab4090 (12-15, <=50%): piano-specific transcriber (Kong et al. 2021) instead of Basic Pitch.
# Smoke on 2 songs: note F1 .749 -> .895. (1) note/pc F1 on all 90 renders; (2) 90-song e2e of the default model with
# Kong transcriptions, melody extractor ext5bp@.08 (trained on Basic Pitch noise) and ext6_big@.05; audio_oracle too
# (beat-independent). Separate work dir so the running e6 job's files are not touched.
source scripts/queues/common.sh
until grep -q "E6 DONE" logs/q_e6.log; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.35
python scripts/queues/polite.py --share 12500 --est 40 -- python scripts/trans_cmp.py --work out/e2e_audio90 --out results/trans_cmp90.json > logs/trans_cmp90.log 2>&1
for spec in "melody_ext5bp 0.08 k5" "melody_ext6_big 0.05 k6"; do set -- $spec
  P2G_TRANSCRIBER=kong python scripts/queues/polite.py --share 12500 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes audio_oracle,audio_refine_smooth8 --melody_midi \
    --work out/e2e_audio90k --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/$1/best.pt --melody_thr $2 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e90_kong_tmeldq5_llc_$3.json > logs/e2e90_kong_$3.log 2>&1
done
echo "### KONG DONE $(LC_ALL=C date)"
