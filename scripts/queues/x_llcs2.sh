# lab4090 (free again; polite --share + 3h rule + --resume). Seed replicate of the DEFAULT (tmeldq5_llc recipe, seed 2;
# lab5090-2, where it was queued, keeps rebooting / is unreachable). Then large CSR and a 90-song e2e of both seeds
# (clean MIDI + audio with the smoothed beat grid), so the default's seed spread is measured on the bigger set.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_5bp08 python scripts/queues/polite.py --share 15500 --est 170 -- $G --name llc_s2 --seed 2 --init runs/tmeldq5_mlp/best.pt --steps 1500 \
  --save_steps 1000,1500 --resume --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/llc_s2.log 2>&1 || exit 1
python scripts/queues/polite.py --share 6000 --est 40 -- python scripts/eval_suite.py --system llc_s2_csr --ckpt runs/llc_s2/best.pt --parts cond --n_cond 1000 > logs/eval_llc_s2_csr.log 2>&1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for m in tmeldq5_llc llc_s2; do
  python scripts/queues/polite.py --share 6000 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes midi,audio_refine_smooth8 --melody_midi \
    --work out/e2e_audio90 --ckpt runs/$m/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e90_fp_${m}.json > logs/e2e90_fp_${m}.log 2>&1
done
echo "### LLCS2 DONE $(LC_ALL=C date)"
