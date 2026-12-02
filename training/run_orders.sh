#!/bin/bash
# SDPO (or GRPO) on the order -> IDoc task. Adapted from SDPO's training scripts. Differences: data paths, custom reward, longer prompts/responses,
# configurable batch/loss settings, checkpoint saving, separate log dirs.
#
# Defaults reproduce run1 (job 89415, Chemistry/§3 recipe). The rich-feedback recipe of
# the paper (§4, Table 12; experiments/rich_feedback/run_sdpo.sh) is:
#   TRAIN_BS=32 N=8 MINI_BS=1 LR=1e-6 WARMUP=0 ALPHA=1.0 TOPK=20 EMA=0.01
#
# usage: bash run_orders.sh <suffix>      (settings via env vars below)

set -f   # no filename globbing: ARGS contains [model,extra]
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export N_GPUS_PER_NODE=1
export WANDB_MODE=offline
# SDPO's verl_training.sh sets PYTHONBUFFERED=1 (typo, no effect); without this the
# metric lines reach the log late, in buffered chunks
export PYTHONUNBUFFERED=1
export CC=/usr/bin/gcc CXX=/usr/bin/g++

SUFFIX=${1:?usage: run_orders.sh <suffix>}
VARIANT=${VARIANT:-xml_example}
DATA_ROOT=${DATA_ROOT:-data}   # data_v2: 12,000 train orders, same test splits and example
STEPS=${STEPS:-2}
TEST_FREQ=${TEST_FREQ:-2}
SAVE_FREQ=${SAVE_FREQ:-$STEPS}
KEEP_CKPT=${KEEP_CKPT:-1}      # number of most recent checkpoints kept
SAVE_CONTENTS=${SAVE_CONTENTS:-"[model,optimizer,extra]"}  # [model,extra]: ~7 GB instead of ~21 GB
VAL_BEFORE=${VAL_BEFORE:-True}
TRAIN_BS=${TRAIN_BS:-4}        # orders per step
N=${N:-4}                      # samples per order
MINI_BS=${MINI_BS:-$TRAIN_BS}  # orders per gradient update (updates per step = TRAIN_BS / MINI_BS)
LR=${LR:-1e-5}
WARMUP=${WARMUP:-10}
ALPHA=${ALPHA:-0.5}            # 0 forward KL, 0.5 Jensen-Shannon, 1 reverse KL
TOPK=${TOPK:-100}
EMA=${EMA:-0.05}               # teacher EMA update rate
MAX_RESPONSE=${MAX_RESPONSE:-2048}
MODEL_PATH=${MODEL:-Qwen/Qwen3-1.7B}
REWARD_NAME=${REWARD_NAME:-compute_score}   # compute_score_v3: feedback v3 (same score)
OFFLOAD=${OFFLOAD:-False}      # True: actor params + optimizer and teacher params on CPU between phases (4B on one A100)
GPU_UTIL=${GPU_UTIL:-0.55}     # vLLM share of GPU memory during rollout
N_GPUS=${N_GPUS:-1}
SEED=${SEED:-}
ALGO=${ALGO:-sdpo}             # sdpo | grpo (GRPO baseline: same reward, only the 0/1 score, no feedback, no teacher)                 # set for a repeat run: data order (data.seed) + mini-batch order (data_loader_seed)

WORK=${WORK:-/scratch/$USER}
ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
export PROJECT_ROOT=$WORK/SDPO
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
export USER=${USER:-$(whoami)}
DATA=$ORDERS_DIR/$DATA_ROOT/$VARIANT
LOGDIR=$WORK/sdpo-logs/orders-$SUFFIX
mkdir -p "$LOGDIR"

if [ "$ALGO" = grpo ]; then
  CONFIG=baseline_grpo
  EXP_NAME="ORDERS-GRPO-${VARIANT}-bs${TRAIN_BS}x${N}-mb${MINI_BS}-lr${LR}-${SUFFIX}"
else
  CONFIG=sdpo
  EXP_NAME="ORDERS-SDPO-${VARIANT}-bs${TRAIN_BS}x${N}-mb${MINI_BS}-lr${LR}-alpha${ALPHA}-${SUFFIX}"
fi

ARGS="data.train_files=$DATA/train.parquet \
data.val_files=$DATA/test.parquet \
data.max_prompt_length=4096 \
data.max_response_length=$MAX_RESPONSE \
data.train_batch_size=$TRAIN_BS \
trainer.group_name=SDPO-orders \
actor_rollout_ref.rollout.n=$N \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.optim.lr=$LR \
actor_rollout_ref.actor.optim.lr_warmup_steps=$WARMUP \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BS \
actor_rollout_ref.actor.checkpoint.save_contents=$SAVE_CONTENTS \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.rollout.val_kwargs.n=4 \
trainer.n_gpus_per_node=$N_GPUS \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_UTIL \
actor_rollout_ref.actor.fsdp_config.param_offload=$OFFLOAD \
actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OFFLOAD \
actor_rollout_ref.ref.fsdp_config.param_offload=$OFFLOAD \
custom_reward_function.name=$REWARD_NAME \
trainer.total_training_steps=$STEPS \
trainer.test_freq=$TEST_FREQ \
trainer.save_freq=$SAVE_FREQ \
trainer.max_actor_ckpt_to_keep=$KEEP_CKPT \
trainer.val_before_train=$VAL_BEFORE \
custom_reward_function.path=$ORDERS_DIR/reward.py \
trainer.validation_data_dir=$LOGDIR/val-gens \
trainer.rollout_data_dir=$LOGDIR/rollouts"
if [ "$ALGO" = sdpo ]; then
  ARGS="$ARGS actor_rollout_ref.actor.self_distillation.distillation_topk=$TOPK \
actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=True \
actor_rollout_ref.actor.self_distillation.alpha=$ALPHA \
actor_rollout_ref.actor.self_distillation.teacher_update_rate=$EMA \
actor_rollout_ref.actor.self_distillation.include_environment_feedback=True"
fi
# EXTRA_ARGS: further Hydra overrides, e.g. actor_rollout_ref.model.use_fused_kernels=True (memory only, same math)
if [ -n "$EXTRA_ARGS" ]; then
  ARGS="$ARGS $EXTRA_ARGS"
fi
if [ -n "$SEED" ]; then
  ARGS="$ARGS data.seed=$SEED actor_rollout_ref.actor.data_loader_seed=$SEED"
fi

echo "----------------------------------------------------------------"
echo "Experiment: $EXP_NAME"
echo "Data: $DATA   Logs: $LOGDIR"
echo "orders-demo commit: $(git -C $ORDERS_DIR rev-parse --short HEAD 2>/dev/null)"
echo "Settings: ALGO=$ALGO CONFIG=$CONFIG MODEL=$MODEL_PATH TRAIN_BS=$TRAIN_BS N=$N MINI_BS=$MINI_BS LR=$LR WARMUP=$WARMUP ALPHA=$ALPHA TOPK=$TOPK EMA=$EMA SAVE_CONTENTS=$SAVE_CONTENTS REWARD=$REWARD_NAME OFFLOAD=$OFFLOAD GPU_UTIL=$GPU_UTIL N_GPUS=$N_GPUS SEED=${SEED:-default} EXTRA_ARGS=${EXTRA_ARGS:-none}"
echo "----------------------------------------------------------------"

# TASK (3rd arg) is only a label here: it sets the checkpoint dir sdpo-ckpt/orders/<variant>
bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG" "orders/$VARIANT" $ARGS
