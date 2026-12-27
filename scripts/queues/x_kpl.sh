# lab5090-0 (12-16, <=50%): Kong e2e follow-up. Kong (onset .3, pedal dropped) gave MA +.040 ± .008 but CA -.042 ± .009 vs
# Basic Pitch (audio_oracle: CA .768 vs .811 -> not the beat grid; chord recognition on Kong notes). Hypotheses:
#   kp  : note ends cut at key release while the pedal holds them -> extend by sustain pedal (kong_pedal)
#   kpl : also missed quiet notes (Kong finds 89% as many notes as the reference) -> kong_pedal with onset thr .2
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.35 TF_FORCE_GPU_ALLOW_GROWTH=true
P2G_KONG_ONSET=0.2 P2G_TRANSCRIBER=kong_pedal python scripts/queues/polite.py --share 12500 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes audio_oracle,audio_refine_smooth8 --melody_midi \
  --work out/e2e_audio90kpl --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e90_kong_tmeldq5_llc_kpl.json > logs/e2e90_kong_kpl.log 2>&1
echo "### kpl DONE $(LC_ALL=C date)"
