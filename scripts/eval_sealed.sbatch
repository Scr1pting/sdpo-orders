#!/bin/bash
#SBATCH --job-name=sealed-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# Sealed test set (200 orders, see README): one model, one prompt variant, split test_sealed, 4 samples per order.
# The report's test numbers come from one A100 80 GB (bf16) per run. Outputs go to outputs/<name>.
# usage: sbatch scripts/eval_sealed.sbatch <name> <merged model dir or HF id> <variant>

# Paths (see README): WORK holds SDPO/ (with its .venv), this repository as orders-demo/ (or set ORDERS_DIR),
# sdpo-logs/ and sdpo-ckpt/.
WORK=${WORK:-/scratch/$USER}
ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
export HF_HOME=${HF_HOME:-$WORK/.hf}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/.cache/vllm}
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
module unload gcc/13.3 2>/dev/null || true   # cluster-specific: the module's compiler broke Triton builds
export CC=/usr/bin/gcc CXX=/usr/bin/g++
source "$WORK/SDPO/.venv/bin/activate"
cd "$ORDERS_DIR"
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, commit $(git rev-parse --short HEAD 2>/dev/null)"
uvx nvitop -1 2>&1 | grep -E "MiB|GiB" || true   # GPUs may be shared: record what else runs on them
export HF_HUB_OFFLINE=1
NAME=${1:?name}; MODEL=${2:?model}; VARIANT=${3:?variant}
test -f "data_sealed/$VARIANT/test_sealed.json" || { echo "no data_sealed/$VARIANT/test_sealed.json in $PWD"; exit 1; }
python scripts/eval_vllm.py --name "$NAME" --model "$MODEL" --variants "$VARIANT" --data data_sealed \
  --splits test_sealed --n 4
