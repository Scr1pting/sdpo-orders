#!/bin/bash
# SFT of Qwen3-4B on gold IDocs (XML task), off-policy comparison for drift-eval.
# usage: bash run_sft.sh <name>      settings via env vars below
set -eu
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export WANDB_MODE=offline PYTHONUNBUFFERED=1 CC=/usr/bin/gcc CXX=/usr/bin/g++
NAME=${1:?usage: run_sft.sh <name>}
SEED=${SEED:-42}
LR=${LR:-1e-5}
N_ORDERS=${N_ORDERS:-1280}       # 80 steps x 16 orders, as many orders as the RL runs saw
BS=${BS:-16}
MICRO=${MICRO:-1}
STEPS=${STEPS:-null}             # null: one epoch over N_ORDERS
# Paths as in the repository README; SFT data in training/sft/data/ (README in this folder)
WORK=${WORK:-/scratch/$USER}
ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
D=$ORDERS_DIR/training/sft
OUT=$WORK/sdpo-ckpt/sft/$NAME
export PYTHONPATH=$WORK/SDPO:$D
echo "SFT $NAME: SEED=$SEED LR=$LR N_ORDERS=$N_ORDERS BS=$BS MICRO=$MICRO STEPS=$STEPS out=$OUT"
torchrun --standalone --nnodes=1 --nproc_per_node=1 -m verl.trainer.fsdp_sft_trainer \
  data.train_files=$D/data/train.parquet data.val_files=$D/data/val.parquet \
  data.custom_cls.path=$D/orders_sft_dataset.py data.custom_cls.name=OrdersSFTDataset \
  data.prompt_key=prompt data.response_key=response \
  data.max_length=5120 data.truncation=error \
  data.train_batch_size=$BS data.micro_batch_size_per_gpu=$MICRO \
  data.train_max_samples=$N_ORDERS +data.shuffle=True +data.seed=$SEED \
  model.partial_pretrain=Qwen/Qwen3-4B model.enable_gradient_checkpointing=True \
  model.fsdp_config.offload_params=True model.fsdp_config.cpu_offload=True \
  optim.lr=$LR optim.weight_decay=0.01 optim.clip_grad=1.0 \
  optim.lr_warmup_steps_ratio=0.1 optim.lr_scheduler=cosine \
  model.strategy=fsdp use_remove_padding=True \
  trainer.default_local_dir=$OUT trainer.project_name=orders-sft trainer.experiment_name=$NAME \
  trainer.total_epochs=1 trainer.total_training_steps=$STEPS trainer.seed=$SEED \
  trainer.n_gpus_per_node=1 trainer.logger=[console] trainer.save_freq=-1 trainer.test_freq=-1 \
  trainer.max_ckpt_to_keep=1 'trainer.checkpoint.save_contents=[hf_model]'
