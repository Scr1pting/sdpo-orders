#!/bin/bash
#SBATCH --job-name=teacher-check-v7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Teacher check on training rollouts with the field-assignment feedback (scripts/teacher_check_v7.py).
# usage: sbatch scripts/teacher_check_v7.sbatch <name> <rollouts dir> [teacher_check_v7.py args]
#   report, Appendix E: <name> = teacher_check_v8, rollouts of the v5 run with EMA 0.05, --steps 41 50 --style v8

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
python scripts/teacher_check_v7.py --name "$1" --rollouts "$2" "${@:3}"
