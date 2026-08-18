#!/usr/bin/env bash
#SBATCH --job-name=fb-train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --output=%x-%j.out
#
# DGX / Base Command style SLURM launch: one torchrun per node, ranks join
# via c10d rendezvous. Submit from the repo root: sbatch launch/slurm_train.sbatch

set -euo pipefail

FLASHBLADE=${FLASHBLADE:-/mnt/flashblade}
export HF_HOME="$FLASHBLADE/hf-cache"
export HF_XET_HIGH_PERFORMANCE=1   # hf_transfer is deprecated; Xet is the fast path
# export HF_HUB_OFFLINE=1          # enable once tokenizer/model caches are warm
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,docker0}"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=29500

srun --kill-on-bad-exit=1 torchrun \
  --nnodes "$SLURM_NNODES" \
  --nproc_per_node "$SLURM_GPUS_PER_NODE" \
  --rdzv_backend c10d \
  --rdzv_endpoint "$MASTER_ADDR:$MASTER_PORT" \
  --rdzv_id "$SLURM_JOB_ID" \
  train.py \
  --data-path "$FLASHBLADE/datasets/fineweb-edu-4k" \
  --ckpt-dir "$FLASHBLADE/checkpoints" \
  --run-name "fb-train-$SLURM_JOB_ID" \
  --model-name Qwen/Qwen2.5-7B --from-scratch \
  --micro-batch-size 2 --grad-accum 4 \
  --gradient-checkpointing \
  --deepspeed ds_configs/zero1.json
