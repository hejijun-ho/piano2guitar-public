# Round 8 (lab4090). ext6_big beats ext5bp on transcribed dev (.759 vs .678, oracle tempo) but not in the audio e2e
# (estimated beats) and clean F1 is unchanged (.814 vs .812). Two follow-ups:
#  (1) diagnostic e2e with ORACLE beats on audio: does the extractor gain show up when the tempo grid is right?
#  (2) the arranger was trained on ext5bp@.08 melodies; retrain the llc step on ext6_big@.05 melodies (train/deploy
#      match for the new extractor), then full-pipeline e2e with ext6_big@.05.
source scripts/queues/common.sh
python scripts/precompute_lmel.py runs/melody_ext6_big/best.pt 0.05 _6big05 pop909 > logs/lmel_6big05.log 2>&1 || exit 1
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_6big05 $G --name llc6 --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/llc6.log 2>&1 &
TRAIN=$!
source ~/miniconda3/etc/profile.d/conda.sh; conda activate p2g_e2e
export TF_FORCE_GPU_ALLOW_GROWTH=true P2G_SF2=$HOME/mir-project/assets/MuseScore_General.sf3
for mel in melody_ext5bp:0.08 melody_ext6_big:0.05; do m=${mel%%:*}; t=${mel#*:}
  python scripts/e2e_audio.py --n 30 --bars 32 --modes audio_oracle --ckpt runs/tmeldq5_llc/best.pt --melody_ckpt runs/$m/best.pt \
    --melody_thr $t --chord_ckpt runs/chord_e200_d384_c256/best.pt --beam 2 --G 8 --oct 1.0 \
    --out results/e2e30_oracle_llc_${m}_t$t.json > logs/e2e30_oracle_llc_$m.log 2>&1
done
echo "### ORACLE DIAG DONE $(LC_ALL=C date)"
wait $TRAIN
python scripts/e2e_audio.py --n 30 --bars 32 --modes midi,audio_refine --melody_midi --ckpt runs/llc6/best.pt --melody_ckpt runs/melody_ext6_big/best.pt \
  --melody_thr 0.05 --chord_ckpt runs/chord_e200_d384_c256/best.pt --beam 2 --G 8 --oct 1.0 --out results/e2e30_fp_llc6_ext6big_t0.05.json > logs/e2e30_fp_llc6.log 2>&1
conda activate p2g
python scripts/eval_suite.py --system llc6_csr --ckpt runs/llc6/best.pt --parts cond --n_cond 1000 > logs/eval_llc6_csr.log 2>&1
echo "### MEL6B DONE $(LC_ALL=C date)"
