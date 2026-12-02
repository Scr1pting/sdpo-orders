#!/bin/bash
#SBATCH --job-name=eval-ckpt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
# Merge an FSDP checkpoint (model only is enough) into a Hugging Face model, then evaluate it like the untrained model.
# usage: sbatch scripts/eval_checkpoint.sbatch <ckpt .../global_step_N> <name> <data root> <variant> [eval_vllm.py args]
#   e.g. sbatch scripts/eval_checkpoint.sbatch $WORK/sdpo-ckpt/orders/xml_example_pce_spec_rules/<experiment>/global_step_80 \
#        sdpo-xml_s80 data_sealed xml_example_pce_spec_rules --splits test_sealed --n 4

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
CKPT=${1:?checkpoint dir}; NAME=${2:?name}; DATA=${3:?data root}; VARIANT=${4:?variant}
MERGED=$WORK/sdpo-ckpt/merged/$NAME
set -e
if [ ! -f "$MERGED/config.json" ]; then
  (cd "$WORK/SDPO" && python -m verl.model_merger merge --backend fsdp --local_dir "$CKPT/actor" --target_dir "$MERGED")
fi
python scripts/eval_vllm.py --model "$MERGED" --name "$NAME" --data "$DATA" --variants "$VARIANT" --splits test test_id "${@:5}"
