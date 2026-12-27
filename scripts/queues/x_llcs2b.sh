# lab4090, 12-15 hard cap (mir + msuff <= 50% of the card incl. CUDA context): llc_s2 was at 16 GB (66%) -> stopped at
# step 1445; resume from resume.pt (step 1400) at P2G_MEM_FRACTION 0.45 (11 GB) with --micro 8 (same batch, smaller
# chunks), then CSR, then the 90-song e2e of both seeds at 0.35 (Basic Pitch / TF needs room beside torch).
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 8 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_MEM_FRACTION=0.45
P2G_LMEL=_5bp08 python scripts/queues/polite.py --share 12500 --est 30 -- $G --name llc_s2 --seed 2 --init runs/tmeldq5_mlp/best.pt --steps 1500 \
  --save_steps 1000,1500 --resume --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" >> logs/llc_s2.log 2>&1 || exit 1
python scripts/queues/polite.py --share 12500 --est 40 -- python scripts/eval_suite.py --system llc_s2_csr --ckpt runs/llc_s2/best.pt --parts cond --n_cond 1000 > logs/eval_llc_s2_csr.log 2>&1
echo "### LLCS2 TRAIN+CSR DONE $(LC_ALL=C date)"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.35
for m in tmeldq5_llc llc_s2; do
  python scripts/queues/polite.py --share 12500 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes midi,audio_refine_smooth8 --melody_midi \
    --work out/e2e_audio90 --ckpt runs/$m/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
    --beam 2 --G 8 --oct 1.0 --out results/e2e90_fp_${m}.json > logs/e2e90_fp_${m}.log 2>&1
done
echo "### LLCS2 DONE $(LC_ALL=C date)"
