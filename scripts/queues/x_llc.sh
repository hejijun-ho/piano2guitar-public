# Round 8 (lab4090): train on the deployment input. Full-pipeline e2e is predicted by the LLc input (learned melody
# ext5bp@.08 + learned chords), not by T1/T2 (x4tmel5b, tmeldq6: better segment CA, no e2e gain). So continue the
# default tmeldq5 with prompts whose melody AND chords come from the learned extractors (each p=.5, independent),
# then oracle content (LLc) + 30-song full-pipeline e2e directly.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.0,\"play\":0.0}"
COMMON="--eval_every 200 --micro 16 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
P2G_LMEL=_5bp08 $G --name tmeldq5_llc --init runs/tmeldq5_mlp/best.pt --steps 1500 --save_steps 1000,1500 --lr 5e-6 $COMMON \
   --p_lmel 0.5 --p_lchord 0.5 --diff_target --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" > logs/tmeldq5_llc.log 2>&1
python scripts/eval_suite.py --system tmeldq5_llc_csr --ckpt runs/tmeldq5_llc/best.pt --parts cond --n_cond 1000 > logs/eval_tmeldq5_llc_csr.log 2>&1
for m in tmeldq5_mlp tmeldq6_mlp tmeldq5_llc; do
  [ -f results/oracle_content_${m}_llc.json ] || python scripts/oracle_content.py --ckpt runs/$m/best.pt --melody_ckpt runs/melody_ext5bp/best.pt --melody_thr 0.08 \
     --chord_ckpt runs/chord_e200_d384_c256/best.pt --out results/oracle_content_${m}_llc.json > logs/oc_${m}_llc.log 2>&1
done
bash scripts/queues/x_e2esweep.sh tmeldq5_llc_t08 runs/tmeldq5_llc/best.pt 0.08
echo "### LLC DONE $(LC_ALL=C date)"
