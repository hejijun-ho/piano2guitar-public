# Re-run of the llc6 part of x_mel6b.sh: GRPO (14.5 GB) + the concurrent TF/Basic-Pitch e2e OOM'd the 24 GB 4090.
# (2nd OOM: another user's job holds 14.8 GB on the 4090 -> train via polite.py --share, i.e. wait for 15.5 GB free.)
# Wait for the oracle-beat diagnostic, stop the rest of x_mel6b, then train alone and evaluate.
source scripts/queues/common.sh
until grep -q "ORACLE DIAG DONE" logs/q_mel6b.log; do sleep 30; done
tmux kill-session -t mel6b 2>/dev/null
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_6big05 python scripts/queues/polite.py --share 15500 -- $G --name llc6 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/llc6.log 2>&1 || exit 1
python scripts/queues/polite.py --share 6000 -- python scripts/eval_suite.py --system llc6_csr --ckpt runs/llc6/best.pt --parts cond --n_cond 1000 > logs/eval_llc6_csr.log 2>&1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt runs/llc6/best.pt --melody_ckpt runs/melody_ext6_big/best.pt \
  --melody_thr 0.05 --chord_ckpt runs/chord_e200_d384_c256/best.pt --beam 2 --G 8 --oct 1.0 --out results/e2e30_fp_llc6_ext6big_t0.05.json > logs/e2e30_fp_llc6.log 2>&1
echo "### LLC6 DONE $(LC_ALL=C date)"
