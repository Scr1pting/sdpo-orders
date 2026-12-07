#!/bin/bash
#SBATCH --job-name=orders-sft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# One SFT run on one A100 80 GB (about 1-1.5 hours). usage: [SEED=.. LR=..] sbatch training/sft/sft.sbatch <name>
WORK=${WORK:-/scratch/$USER}
ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
export HF_HOME=${HF_HOME:-$WORK/.hf}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/.cache/vllm}
cd "$WORK/SDPO" && source .venv/bin/activate
module unload gcc/13.3 2>/dev/null || true   # cluster-specific: the module's compiler broke Triton builds
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date +%H:%M:%S)"
uvx nvitop -1 2>&1 | grep -E "MiB|GiB" || true   # GPUs may be shared: record what else runs on them
bash "$ORDERS_DIR/training/sft/run_sft.sh" "$1" || exit 1
echo "done $(date +%H:%M:%S)"
