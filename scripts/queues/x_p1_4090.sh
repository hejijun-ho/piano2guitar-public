# lab4090 (12-15, hard 50% cap incl. CUDA context): llc_p1 = tmeldq5_mlp + 1500 steps with ONLY deployment inputs
# (p_lmel 1.0, p_lchord 1.0; default tmeldq5_llc used .5/.5), at 0.45 / --micro 8. Then CSR, LLc oracle content
# for llc_s2 and llc_p1, and the 90-song e2e of llc_p1 at 0.35.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 8 --gen_chunk 128 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_MEM_FRACTION=0.45
P2G_LMEL=_5bp08 python scripts/queues/polite.py --share 12500 --est 170 -- $G --name llc_p1 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --resume \
  --lr 5e-6 $COMMON --p_lmel 1.0 --p_lchord 1.0 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/llc_p1.log 2>&1 || exit 1
python scripts/queues/polite.py --share 12500 --est 40 -- python scripts/eval_suite.py --system llc_p1_csr --ckpt runs/llc_p1/best.pt --parts cond --n_cond 1000 > logs/eval_llc_p1_csr.log 2>&1
for m in llc_s2 llc_p1; do
  python scripts/queues/polite.py --share 12500 --est 30 -- python scripts/oracle_content.py --ckpt runs/$m/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 \
    --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_${m}_llc.json > logs/oc_$m.log 2>&1
done
echo "### P1 TRAIN+EVAL DONE $(LC_ALL=C date)"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3 P2G_MEM_FRACTION=0.35
python scripts/queues/polite.py --share 12500 --est 100 -- python scripts/e2e_audio.py --n 90 --bars 32 --modes midi,audio_refine_smooth8 --melody_midi \
  --work out/e2e_audio90 --ckpt runs/llc_p1/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 --chord_ckpt runs/chord_e200_d384_c256/best.pt \
  --beam 2 --G 8 --oct 1.0 --out results/e2e90_fp_llc_p1.json > logs/e2e90_fp_llc_p1.log 2>&1
echo "### P1 DONE $(LC_ALL=C date)"
