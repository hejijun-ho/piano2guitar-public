# lab4090 (polite --share). Chord-recogniser bar phase on 90 songs: 'chordchange' 65 -> 70 right (fixes 9, breaks 4);
# 'chordconf' fails (35). Try 'chordmix' (chord-change score + 0.5 x refine's own phase score), then the 90-song e2e
# of both chord variants (compare with refine_smooth8 in results/e2e90_beats_llc.json).
source scripts/queues/common.sh
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
: python scripts/queues/polite.py --share 4000 --est 40 -- python scripts/beat_diag.py --n 90 --work out/e2e_audio90 --variants chordmix \
  --out results/beat_diag90_mix.json > logs/beat_diag90_mix.log 2>&1
python scripts/queues/polite.py --share 6000 --est 90 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes audio_refine_smooth_cc,audio_refine_smooth_ccmix \
  --work out/e2e_audio90 --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e90_phase_llc.json > logs/e2e90_phase_llc.log 2>&1
echo "### PHASE2 DONE $(LC_ALL=C date)"
