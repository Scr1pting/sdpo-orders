#!/bin/bash
#SBATCH --job-name=teacher-tokens
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Token-level teacher tests (scripts/teacher_tokens.py), fp32. Inputs are read by absolute path.
# usage: [OUT=outputs/<name>] sbatch scripts/teacher_tokens.sbatch [teacher_tokens.py args]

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
python scripts/teacher_tokens.py --out "${OUT:-outputs/teacher_tokens}" --dtype float32 "$@"
