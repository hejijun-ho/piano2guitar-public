# lab5090-0 (12-18): llc_lis3 + the classmate's voicing reward (PR #3, p2g/rewards/voicing.py).
# llc_lis3 cuts notes toward B2 (91 notes/clip) but still loses some chord tones (T1 CA .92 -> .88): the density hinge
# cannot tell a doubled note from a chord tone. The voicing reward penalises same-onset pitch-class doublings and rewards
# source chord-tone coverage; on the classmate's 24-song test it cut doublings 25% with no chord loss.
# llc_lisv : llc_lis3 recipe + doubling 0.5 + chord_coverage 1.0 (main arm: fewer notes AND keep chords?)
# llc_lisv2: voicing instead of the density hinge (classmate's arm on our recipe; does it alone cut enough notes?)
# Same init (tmeldq5_llc), steps and seed as llc_lis3 so the runs compare directly.
source scripts/queues/common.sh
RW='"mel_strict":1.0,"harm_chordrec":1.0'
NP="\"w_base\":{\"mel\":1.0,\"harm\":1.5,\"play\":0.0}"
COMMON="--eval_every 200 --micro 8 --gen_chunk 96 --style_match 0.5 --style_level --masked_lp --beta 0.01 --kl_clip 5 --ref_reset 200"
export P2G_MEM_FRACTION=0.45
run() {
  name=$1; lis=$2
  P2G_LMEL=_5bp08 python scripts/queues/polite.py --share 10000 --est 120 -- $G --name $name --seed 1 --init runs/tmeldq5_llc/best.pt --steps 600 \
    --save_steps 400,600 --resume --lr 5e-6 $COMMON --p_lmel 0.5 --p_lchord 0.5 --diff_target --lis_w "$lis" \
    --reward "{$RW,\"diff_mode\":\"quantile\",$NP}" >> logs/$name.log 2>&1 || return 1
  python scripts/queues/polite.py --share 10000 --est 40 -- python scripts/eval_suite.py --system ${name}_csr --ckpt runs/$name/best.pt --parts cond --n_cond 1000 > logs/eval_${name}_csr.log 2>&1
  echo "### $name DONE $(LC_ALL=C date)"
}
run llc_lisv '{"top":1.0,"sync":1.0,"npq":0.5,"npq_target":3.4,"doubling":0.5,"chord_coverage":1.0}'
run llc_lisv2 '{"top":1.0,"sync":1.0,"doubling":0.5,"chord_coverage":1.0}'
