#!/bin/bash
#SBATCH --job-name=sdpo-orders
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# One training run on one 80 GB GPU (Qwen3-4B with OFFLOAD=True peaks at ~78 GB; a 32 GB GPU is too small).
# usage: [STEPS=.. TEST_FREQ=.. ...] sbatch [--time=HH:MM:SS] training/orders.sbatch <suffix>   (settings: README)

WORK=${WORK:-/scratch/$USER}
export ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
export HF_HOME=${HF_HOME:-$WORK/.hf}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/.cache/vllm}
cd "$WORK/SDPO"
source .venv/bin/activate
module unload gcc/13.3 2>/dev/null || true   # cluster-specific
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
uvx nvitop -1 2>&1 | grep -E "MiB|GiB" || true   # GPUs may be shared: record what else runs on them
bash "$ORDERS_DIR/training/run_orders.sh" "$1"
