#!/bin/bash
#SBATCH --job-name=drift-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# usage: sbatch run.sbatch <python script and args>   (runs from this directory; one A100 80 GB, see PLAN.md)
# Paths as in the repository README: WORK holds SDPO/ (with its .venv).
WORK=${WORK:-/scratch/$USER}
export HF_HOME=${HF_HOME:-$WORK/.hf}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/.cache/vllm}
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
module unload gcc/13.3 2>/dev/null || true   # cluster-specific: the module's compiler broke Triton builds
export CC=/usr/bin/gcc CXX=/usr/bin/g++
source "$WORK/SDPO/.venv/bin/activate"
cd "$SLURM_SUBMIT_DIR"
echo "node $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date +%T)"
uvx nvitop -1 2>&1 | grep -E "MiB|GiB" || true
if [[ "$1" == *.sh ]]; then bash "$@"; else python "$@"; fi
echo "done $(date +%T)"
