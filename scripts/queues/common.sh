# shared helpers for the run queues (source from the repo root). These queue files are the exact
# experiment records behind the README tables; each host ran one queue in its own tmux session.
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate p2g
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S1=runs/s1_simp_pz/best.pt
G="python scripts/train_grpo.py --rollout_mode grammar --lr 2e-6"
ABL="--steps 800 --eval_every 200"
grpo() { name=$1; shift; echo "### $(date) grpo $name"; $G --name $name "$@" > logs/$name.log 2>&1; }
ev() { sys=$1; shift; echo "### $(date) eval $sys"; python scripts/eval_suite.py --system $sys "$@" > logs/eval_$sys.log 2>&1; }
